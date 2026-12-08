// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>

#include <Eigen/Dense>
#include <SeQuant/core/context.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <qdk/chemistry/algorithms/dynamical_correlation_calculator.hpp>
#include <qdk/chemistry/algorithms/effective_hamiltonian.hpp>
#include <qdk/chemistry/algorithms/hamiltonian.hpp>
#include <qdk/chemistry/algorithms/localization.hpp>
#include <qdk/chemistry/algorithms/mc.hpp>
#include <qdk/chemistry/algorithms/scf.hpp>
#include <qdk/chemistry/data/ansatz.hpp>
#include <qdk/chemistry/data/hamiltonian_containers/canonical_four_center.hpp>
#include <qdk/chemistry/data/orbitals.hpp>
#include <qdk/chemistry/data/two_body_symmetry.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qdk/chemistry/algorithms/microsoft/effective_hamiltonian/dsrg_pt2_kernel.hpp"
#include "qdk/chemistry/algorithms/microsoft/reference_rdms.hpp"
#include "qdk/chemistry/utils/mo_transforms.hpp"
#include "qdk/chemistry/utils/tensor_index.hpp"
#include "ut_common.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using qdk::chemistry::algorithms::DynamicalCorrelationCalculatorFactory;
using qdk::chemistry::algorithms::EffectiveHamiltonianConstructorFactory;
using qdk::chemistry::algorithms::HamiltonianConstructorFactory;
using qdk::chemistry::algorithms::LocalizerFactory;
using qdk::chemistry::algorithms::MultiConfigurationCalculatorFactory;
using qdk::chemistry::algorithms::ScfSolverFactory;
namespace dsrg = qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail;
namespace rdm_ns = qdk::chemistry::algorithms::microsoft::reference_rdms;
namespace qcd = qdk::chemistry::data;
namespace qcu = qdk::chemistry::utils;

template <typename Derived>
double max_abs(const Eigen::MatrixBase<Derived>& value) {
  return value.cwiseAbs().maxCoeff();
}

// Per-spin one-body and chemist aa, ab and bb two-body integrals.
struct SpinIntegrals {
  std::array<Eigen::MatrixXd, 2> one_body;
  std::array<Eigen::VectorXd, 3> two_body;

  qcu::TwoBodyBlocks blocks() const {
    return {std::cref(two_body[0]), std::cref(two_body[1]),
            std::cref(two_body[2])};
  }
};

// Core, four active and virtual orbitals with ascending energies, eightfold
// symmetric integrals and a correlated closed-shell CAS(4,4) reference.
struct Window {
  int norb;
  Eigen::MatrixXd one_body;
  Eigen::VectorXd two_body;
  dsrg::Roles roles;
  rdm_ns::ReferenceRdms reference;

  SpinIntegrals restricted() const {
    return {{one_body, one_body}, {two_body, two_body, two_body}};
  }
  SpinIntegrals rotated(const Eigen::MatrixXd& alpha,
                        const Eigen::MatrixXd& beta) const {
    return {{qcu::rotate_one_body(one_body, alpha),
             qcu::rotate_one_body(one_body, beta)},
            {qcu::rotate_two_body(two_body, alpha, alpha, norb),
             qcu::rotate_two_body(two_body, alpha, beta, norb),
             qcu::rotate_two_body(two_body, beta, beta, norb)}};
  }
  dsrg::Operator downfold(const SpinIntegrals& integrals, bool spin_free,
                          double flow = 0.5) const {
    return dsrg::downfold(integrals.one_body, integrals.blocks(), 0.3,
                          reference, roles, flow, spin_free)
        .op;
  }
};

Window make_window(int core, int virtuals) {
  constexpr int active = 4;
  const int norb = core + active + virtuals;
  Window window{norb,
                Eigen::MatrixXd(norb, norb),
                Eigen::VectorXd(dsrg::n4(norb)),
                {},
                {}};
  for (int p = 0; p < norb; ++p) {
    for (int q = 0; q < norb; ++q)
      window.one_body(p, q) =
          0.05 * (std::cos(p + 2.0 * q) + std::cos(q + 2.0 * p));
    window.one_body(p, p) += -2.0 + 4.0 * p / norb;
    window.roles[p < core ? 0 : p < core + active ? 1 : 2].push_back(p);
  }
  const auto pair = [norb](int p, int q) {
    return std::min(p, q) * norb + std::max(p, q);
  };
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q)
      for (int r = 0; r < norb; ++r)
        for (int s = 0; s < norb; ++s) {
          const int left = pair(p, q), right = pair(r, s);
          window.two_body(qdk::chemistry::utils::index4(p, q, r, s, norb)) =
              0.03 * std::cos(0.37 * std::min(left, right) +
                              0.11 * std::max(left, right));
        }
  std::vector<qcd::Configuration> determinants;
  for (const auto* occupations :
       {"2200", "2020", "2002", "0220", "0202", "0022"})
    determinants.push_back(
        qcd::Configuration::from_spin_half_string(occupations));
  Eigen::VectorXd coefficients(determinants.size());
  coefficients << 0.9, -0.25, 0.2, 0.15, -0.1, 0.05;
  const std::vector<std::size_t> modes = {0, 1, 2, 3};
  window.reference = rdm_ns::prepare_reference_rdms(
      rdm_ns::remap_reference(
          qcd::StateVectorContainer(
              coefficients.normalized(), determinants,
              testing::create_test_orbitals(active, active)),
          modes, modes, {}),
      false);
  return window;
}

// Orthogonal rotation of the core and of the virtual orbitals among
// themselves.
Eigen::MatrixXd external_rotation(const Window& window, double angle) {
  Eigen::MatrixXd rotation =
      Eigen::MatrixXd::Identity(window.norb, window.norb);
  for (const auto* block : {&window.roles[0], &window.roles[2]}) {
    const int size = static_cast<int>(block->size());
    Eigen::MatrixXd seed(size, size);
    for (int row = 0; row < size; ++row)
      for (int col = 0; col < size; ++col)
        seed(row, col) = std::cos(angle * (row + 1) + 0.7 * col);
    rotation(*block, *block) =
        Eigen::MatrixXd(seed.householderQr().householderQ());
  }
  return rotation;
}

// Semicanonicalization makes the operator independent of the core and virtual
// bases, which may differ between spins and then take the per-spin path.
TEST(DsrgPT2Test, CoreAndVirtualRotationsLeaveOperatorUnchanged) {
  const auto window = make_window(2, 3);
  const auto restricted = window.restricted();
  const auto expected = window.downfold(restricted, true);
  const auto bare = window.downfold(restricted, true, 0.0);
  EXPECT_GT(max_abs(expected.two[1] - bare.two[1]), 1e-4);
  const auto rotated =
      window.downfold(window.rotated(external_rotation(window, 0.4),
                                     external_rotation(window, 1.1)),
                      false);
  EXPECT_NEAR(rotated.scalar, expected.scalar, 1e-12);
  for (int spin = 0; spin < 2; ++spin)
    EXPECT_LT(max_abs(rotated.one[spin] - expected.one[spin]), 1e-12);
  EXPECT_LT(max_abs(rotated.two[1] - expected.two[1]), 1e-12);
  EXPECT_LT(max_abs(rotated.two[0] - rotated.two[2]), 1e-12);
}

TEST(DsrgPT2Test, ThreadCountDoesNotChangeResults) {
#ifndef _OPENMP
  GTEST_SKIP() << "OpenMP is disabled";
#else
  const int threads = omp_get_max_threads();
  const auto check_determinism = [&](const Window& window, bool spin_free) {
    const auto integrals = spin_free
                               ? window.restricted()
                               : window.rotated(external_rotation(window, 0.4),
                                                external_rotation(window, 1.1));
    omp_set_num_threads(1);
    const auto serial = window.downfold(integrals, spin_free);
    omp_set_num_threads(4);
    const auto parallel = window.downfold(integrals, spin_free);
    omp_set_num_threads(threads);
    EXPECT_EQ(serial.scalar, parallel.scalar);
    for (int spin = 0; spin < 2; ++spin)
      EXPECT_TRUE(serial.one[spin] == parallel.one[spin]);
    for (int block = 0; block < 3; ++block)
      EXPECT_TRUE(serial.two[block] == parallel.two[block]);
  };
  // Correlated CAS(4,4) exercises the cumulant and plan loops; a 16-orbital
  // active space (16^4 = 65536 = min_parallel_work) exercises the Fock,
  // bare_operator, add_projection and operand loops.
  const auto correlated = make_window(2, 12);
  Window large{
      22, Eigen::MatrixXd(22, 22), Eigen::VectorXd(dsrg::n4(22)), {}, {}};
  for (int p = 0; p < 22; ++p) {
    for (int q = 0; q < 22; ++q)
      large.one_body(p, q) =
          0.03 * (std::cos(p + 2.0 * q) + std::cos(q + 2.0 * p));
    large.one_body(p, p) += -2.0 + 4.0 * p / 22.0;
    large.roles[p < 3 ? 0 : p < 19 ? 1 : 2].push_back(p);
  }
  const auto pair = [](int p, int q) {
    return std::min(p, q) * 22 + std::max(p, q);
  };
  for (int p = 0; p < 22; ++p)
    for (int q = 0; q < 22; ++q)
      for (int r = 0; r < 22; ++r)
        for (int s = 0; s < 22; ++s) {
          const int left = pair(p, q), right = pair(r, s);
          large.two_body(qdk::chemistry::utils::index4(p, q, r, s, 22)) =
              0.02 * std::cos(0.37 * std::min(left, right) +
                              0.11 * std::max(left, right));
        }
  std::vector<std::size_t> large_modes(16);
  std::iota(large_modes.begin(), large_modes.end(), std::size_t{0});
  large.reference = rdm_ns::prepare_reference_rdms(
      rdm_ns::remap_reference(
          qcd::StateVectorContainer(
              qcd::Configuration::from_spin_half_string("2222222200000000"),
              testing::create_test_orbitals(16, 16)),
          large_modes, large_modes, {}),
      false);
  for (const bool spin_free : {true, false}) {
    SCOPED_TRACE(spin_free ? "spin-free" : "per spin");
    check_determinism(correlated, spin_free);
    check_determinism(large, spin_free);
  }
#endif
}

TEST(DsrgPT2Test, RestoresCallerContext) {
  const auto window = make_window(1, 2);
  const auto integrals = window.restricted();
  auto caller = sequant::set_scoped_default_context(
      {.index_basis_registry_shared_ptr = sequant::mbpt::make_min_sr_spaces(
           sequant::mbpt::SpinConvention::None),
       .vacuum = sequant::Vacuum::Physical,
       .first_dummy_index_ordinal = 2});
  const auto original = sequant::get_default_context();
  std::vector<qcd::Configuration> determinants = {
      qcd::Configuration::from_spin_half_string("20"),
      qcd::Configuration::from_spin_half_string("02")};
  Eigen::VectorXd coefficients(2);
  coefficients << 0.8, -0.6;
  const std::vector<std::size_t> modes = {0, 1};
  EXPECT_NO_THROW(rdm_ns::prepare_reference_rdms(
      rdm_ns::remap_reference(
          qcd::StateVectorContainer(coefficients, determinants,
                                    testing::create_test_orbitals(2, 2)),
          modes, modes, {}),
      false));
  EXPECT_EQ(sequant::get_default_context(), original);
  const auto first = window.downfold(integrals, true);
  EXPECT_EQ(sequant::get_default_context(), original);
  auto alternate_scope = sequant::set_scoped_default_context(
      {.index_basis_registry_shared_ptr = sequant::mbpt::make_min_mr_spaces(
           sequant::mbpt::SpinConvention::Legacy),
       .vacuum = sequant::Vacuum::SingleProduct,
       .first_dummy_index_ordinal = 3});
  const auto alternate = sequant::get_default_context();
  const auto second = window.downfold(integrals, true);
  EXPECT_EQ(sequant::get_default_context(), alternate);
  EXPECT_NEAR(second.scalar, first.scalar, 1e-14);
  for (int spin = 0; spin < 2; ++spin)
    EXPECT_LT(max_abs(second.one[spin] - first.one[spin]), 1e-14);
  EXPECT_LT(max_abs(second.two[1] - first.two[1]), 1e-14);
}

// Downfold of a two-orbital CAS with one core and one virtual orbital, with
// the Hamiltonian scaled by `scale` and the flow by 1 / scale^2. Semicanonical
// energies [-2, -0.5, 1, 3] * scale give a zero Pauli-forbidden gap
// 2 * eps_1 == eps_0 + eps_2, while every physical excitation gap is at least
// 0.5 * scale.
std::shared_ptr<qcd::Hamiltonian> downfold_scaled_model(double scale) {
  constexpr int norb = 4;
  const auto window_indices = testing::restricted_index_set(norb, {0, 1, 2, 3});
  const auto empty_indices = testing::restricted_index_set(norb, {});
  const auto p_indices = testing::restricted_index_set(norb, {1, 2});
  const auto core_indices = testing::restricted_index_set(norb, {0});

  Eigen::MatrixXd one_body = Eigen::Vector4d(-2.0, -0.5, 1.0, 3.0).asDiagonal();
  Eigen::VectorXd two_body = Eigen::VectorXd::Zero(dsrg::n4(norb));
  for (const auto [p, q, r, s] : std::array<std::array<int, 4>, 4>{
           {{0, 3, 1, 2}, {3, 0, 2, 1}, {1, 2, 0, 3}, {2, 1, 3, 0}}})
    two_body(qdk::chemistry::utils::index4(p, q, r, s, norb)) = 0.08;
  // Symmetry-forbidden roundoff at a tiny gap.
  two_body(qdk::chemistry::utils::index4(1, 3, 2, 3, norb)) =
      two_body(qdk::chemistry::utils::index4(3, 1, 3, 2, norb)) =
          two_body(qdk::chemistry::utils::index4(2, 3, 1, 3, norb)) =
              two_body(qdk::chemistry::utils::index4(3, 2, 3, 1, norb)) = 1e-16;

  std::vector<qcd::Configuration> determinants = {
      qcd::Configuration::from_spin_half_string("20"),
      qcd::Configuration::from_spin_half_string("02")};
  Eigen::VectorXd coefficients(2);
  coefficients << 0.9, -0.43588989435406733;
  coefficients.normalize();
  auto reference = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          coefficients, determinants,
          std::make_shared<qcd::ModelOrbitals>(p_indices, core_indices)));
  auto window = std::make_shared<qcd::Hamiltonian>(
      std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
          scale * one_body, scale * two_body,
          std::make_shared<qcd::ModelOrbitals>(window_indices, empty_indices),
          0.0, Eigen::MatrixXd::Zero(0, 0)));
  auto constructor =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  constructor->settings().set("flow_parameter", 0.5 / (scale * scale));
  return constructor->run(reference, window, p_indices);
}

TEST(DsrgPT2Test, RestrictedOutputScalesWithTheHamiltonian) {
  const auto unit = downfold_scaled_model(1.0);
  constexpr double scale = 1e4;
  const auto scaled = downfold_scaled_model(scale);
  EXPECT_TRUE(unit->is_restricted());
  EXPECT_TRUE(scaled->is_restricted());
  EXPECT_NEAR(scaled->get_core_energy(), scale * unit->get_core_energy(), 1e-8);
  const auto& [scaled_ha, scaled_hb] = scaled->get_one_body_integrals();
  EXPECT_EQ(scaled_ha, scaled_ha.transpose());
  EXPECT_EQ(scaled_ha, scaled_hb);
  const auto& [scaled_aa, scaled_ab, scaled_bb] =
      scaled->get_two_body_integrals();
  Eigen::VectorXd scratch;
  EXPECT_EQ(
      qcd::detail::fourfold_symmetrized(scaled_aa.data(), 2, scratch, "test"),
      scaled_aa.data());
}

struct LoggerGuard {
  std::shared_ptr<spdlog::logger> logger;
  std::vector<spdlog::sink_ptr> sinks;
  qdk::chemistry::utils::LogLevel level;
  ~LoggerGuard() {
    logger->sinks() = std::move(sinks);
    qdk::chemistry::utils::Logger::set_global_level(level);
  }
};

TEST(DsrgPT2Test, DiagnosticsSkipRoundoffCouplings) {
  auto logger = qdk::chemistry::utils::Logger::get();
  LoggerGuard guard{logger, logger->sinks(),
                    qdk::chemistry::utils::Logger::get_global_level()};
  qdk::chemistry::utils::Logger::set_global_level(
      qdk::chemistry::utils::LogLevel::info);
  for (const auto& [scale, gap] :
       {std::pair{1.0, "6.5"}, std::pair{1e6, "6.5e+06"}}) {
    SCOPED_TRACE("scale=" + std::to_string(scale));
    std::ostringstream captured;
    LoggerGuard sink_guard{logger, logger->sinks(),
                           qdk::chemistry::utils::Logger::get_global_level()};
    logger->sinks().push_back(
        std::make_shared<spdlog::sinks::ostream_sink_mt>(captured));
    downfold_scaled_model(scale);
    const std::string log_text = captured.str();
    EXPECT_NE(log_text.find(std::string("minimum gap=") + gap + " Eh"),
              std::string::npos)
        << log_text;
    EXPECT_NE(log_text.find("maximum amplitude=0.0123"), std::string::npos)
        << log_text;
    EXPECT_EQ(log_text.find("=inf"), std::string::npos) << log_text;
  }

  // Check kernel diagnostic values directly: roundoff at a tiny gap is
  // ignored, and the physical channel sets min_gap and max_amplitude.
  constexpr int norb = 4;
  const Eigen::MatrixXd h1 = Eigen::Vector4d(-2.0, -0.5, 1.0, 3.0).asDiagonal();
  Eigen::VectorXd g2 = Eigen::VectorXd::Zero(dsrg::n4(norb));
  for (const auto [p, q, r, s] : std::array<std::array<int, 4>, 4>{
           {{0, 3, 1, 2}, {3, 0, 2, 1}, {1, 2, 0, 3}, {2, 1, 3, 0}}})
    g2(qdk::chemistry::utils::index4(p, q, r, s, norb)) = 0.08;
  g2(qdk::chemistry::utils::index4(1, 3, 2, 3, norb)) =
      g2(qdk::chemistry::utils::index4(3, 1, 3, 2, norb)) =
          g2(qdk::chemistry::utils::index4(2, 3, 1, 3, norb)) =
              g2(qdk::chemistry::utils::index4(3, 2, 3, 1, norb)) = 1e-16;
  Eigen::VectorXd coeffs(2);
  coeffs << 0.9, -0.43588989435406733;
  coeffs.normalize();
  const auto rdms = rdm_ns::prepare_reference_rdms(
      rdm_ns::remap_reference(
          qcd::StateVectorContainer(
              coeffs,
              {qcd::Configuration::from_spin_half_string("20"),
               qcd::Configuration::from_spin_half_string("02")},
              testing::create_test_orbitals(2, 2)),
          {0, 1}, {0, 1}, {}),
      true);
  const auto down =
      dsrg::downfold({h1, h1}, {std::cref(g2), std::cref(g2), std::cref(g2)},
                     0.0, rdms, {{{0}, {1, 2}, {3}}}, 0.5, true);
  EXPECT_NEAR(down.diagnostics.min_gap, 6.5, 1e-12);
  EXPECT_NEAR(down.diagnostics.max_amplitude,
              0.08 * (1.0 - std::exp(-0.5 * 6.5 * 6.5)) / 6.5, 1e-12);
}

TEST(DsrgPT2Test, RepeatedCallsAgreeAcrossEmptyWindowRoles) {
  const auto core_only = make_window(2, 0);
  const auto virtual_only = make_window(0, 2);
  const auto first = core_only.downfold(core_only.restricted(), true);
  const auto second = virtual_only.downfold(virtual_only.restricted(), true);
  const auto repeated = core_only.downfold(core_only.restricted(), true);
  EXPECT_EQ(first.scalar, repeated.scalar);
  for (int spin = 0; spin < 2; ++spin) {
    EXPECT_TRUE(first.one[spin] == repeated.one[spin]);
    EXPECT_TRUE(second.one[spin].allFinite());
  }
  EXPECT_TRUE(first.two[1] == repeated.two[1]);
  EXPECT_TRUE(second.two[1].allFinite());
}

TEST(DsrgPT2Test, PreservesModelOrbitals) {
  constexpr int norb = 6;
  const auto window_indices =
      testing::restricted_index_set(norb, {0, 1, 2, 3, 4, 5});
  const auto empty_indices = testing::restricted_index_set(norb, {});
  const auto p_indices = testing::restricted_index_set(norb, {1, 2, 3, 4});
  const auto inactive_indices = testing::restricted_index_set(norb, {0});
  const auto basis_set = testing::create_random_basis_set(norb);
  using Basis = std::function<std::shared_ptr<qcd::Orbitals>(
      std::shared_ptr<const qcd::SymmetryBlockedIndexSet>,
      std::shared_ptr<const qcd::SymmetryBlockedIndexSet>)>;
  const Basis model = [](auto active, auto inactive) {
    return std::make_shared<qcd::ModelOrbitals>(active, inactive);
  };
  const Basis coefficients = [&](auto active, auto inactive) {
    return std::make_shared<qcd::Orbitals>(
        Eigen::MatrixXd::Identity(norb, norb), std::nullopt, std::nullopt,
        basis_set, active, inactive);
  };

  Eigen::MatrixXd one_body = Eigen::MatrixXd::Zero(norb, norb);
  Eigen::VectorXd two_body = Eigen::VectorXd::Zero(dsrg::n4(norb));
  for (int i = 0; i < norb; ++i) {
    two_body(qdk::chemistry::utils::index4(i, i, i, i, norb)) = 4.0;
    if (i + 1 < norb) one_body(i, i + 1) = one_body(i + 1, i) = -1.0;
  }
  const auto downfold = [&](const Basis& basis) {
    auto reference = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            qcd::Configuration::from_spin_half_string("2200"),
            basis(p_indices, inactive_indices)));
    auto window = std::make_shared<qcd::Hamiltonian>(
        std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
            one_body, two_body, basis(window_indices, empty_indices), 0.0,
            Eigen::MatrixXd::Zero(0, 0)));
    return EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
        ->run(reference, window, p_indices);
  };
  const auto expected = downfold(coefficients);
  const auto result = downfold(model);
  const auto restored = qcd::Hamiltonian::from_json(result->to_json());
  const auto expect_same_index_set =
      [](const std::shared_ptr<const qcd::SymmetryBlockedIndexSet>& actual,
         const std::shared_ptr<const qcd::SymmetryBlockedIndexSet>& expected) {
        ASSERT_NE(actual, nullptr);
        ASSERT_NE(actual->symmetries(), nullptr);
        EXPECT_EQ(*actual->symmetries(), *expected->symmetries());
        EXPECT_EQ(actual->extents(), expected->extents());
        EXPECT_EQ(actual->labels().size(), expected->labels().size());
        for (const auto& label : expected->labels()) {
          ASSERT_TRUE(actual->has(label));
          const auto actual_idx = actual->indices(label);
          const auto expected_idx = expected->indices(label);
          EXPECT_EQ(
              std::vector<std::uint32_t>(actual_idx.begin(), actual_idx.end()),
              std::vector<std::uint32_t>(expected_idx.begin(),
                                         expected_idx.end()));
        }
      };
  for (const auto& output : {result, restored}) {
    const auto orbitals = output->get_orbitals();
    ASSERT_NE(std::dynamic_pointer_cast<qcd::ModelOrbitals>(orbitals), nullptr);
    EXPECT_TRUE(orbitals->is_restricted());
    EXPECT_EQ(orbitals->get_num_molecular_orbitals(), norb);
    expect_same_index_set(orbitals->active_indices(), p_indices);
    expect_same_index_set(orbitals->inactive_indices(), inactive_indices);
    EXPECT_NEAR(output->get_core_energy(), expected->get_core_energy(), 1e-12);
    EXPECT_LT(max_abs(std::get<0>(output->get_one_body_integrals()) -
                      std::get<0>(expected->get_one_body_integrals())),
              1e-12);
    EXPECT_LT(max_abs(std::get<0>(output->get_two_body_integrals()) -
                      std::get<0>(expected->get_two_body_integrals())),
              1e-12);
  }
}

TEST(DsrgPT2Test, ValidatesReferenceOnBareOnlyPaths) {
  constexpr int norb = 3;
  const auto window_indices = testing::restricted_index_set(norb, {0, 1, 2});
  const auto target_indices = testing::restricted_index_set(norb, {0, 1});
  const auto empty_indices = testing::restricted_index_set(norb, {});
  const auto core_indices = testing::restricted_index_set(norb, {2});
  std::vector<qcd::Configuration> determinants = {
      qcd::Configuration::from_spin_half_string("20"),
      qcd::Configuration::from_spin_half_string("02")};
  const auto orbitals =
      std::make_shared<qcd::ModelOrbitals>(target_indices, core_indices);
  Eigen::VectorXd coefficients = Eigen::VectorXd::Ones(2);
  auto reference = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(coefficients, determinants,
                                                  orbitals));
  const auto make_window = [&](const auto& active, const auto& inactive,
                               Eigen::Index size) {
    return std::make_shared<qcd::Hamiltonian>(
        std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
            Eigen::MatrixXd::Zero(size, size),
            Eigen::VectorXd::Zero(dsrg::n4(size)),
            std::make_shared<qcd::ModelOrbitals>(active, inactive), 0.0,
            Eigen::MatrixXd::Zero(0, 0)));
  };
  const auto full_window = make_window(window_indices, empty_indices, norb);
  const auto target_window = make_window(target_indices, core_indices, 2);

  auto zero_flow =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  zero_flow->settings().set("flow_parameter", 0.0);
  EXPECT_THROW(zero_flow->run(reference, full_window, target_indices),
               std::invalid_argument);

  auto all_active =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  EXPECT_THROW(all_active->run(reference, target_window, target_indices),
               std::invalid_argument);
}

// Energy of the determinant occupying the first `alpha` alpha and `beta` beta
// orbitals of h.
double determinant_energy(const qcd::Hamiltonian& h, int alpha, int beta) {
  const auto [one_alpha, one_beta] = h.get_one_body_integrals();
  const auto [aa, ab, bb] = h.get_two_body_integrals();
  const int m = static_cast<int>(one_alpha.rows());
  double energy = h.get_core_energy() + one_alpha.diagonal().head(alpha).sum() +
                  one_beta.diagonal().head(beta).sum();
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) {
      const auto coulomb = qdk::chemistry::utils::index4(i, i, j, j, m),
                 exchange = qdk::chemistry::utils::index4(i, j, j, i, m);
      if (i < alpha && j < alpha) energy += 0.5 * (aa(coulomb) - aa(exchange));
      if (i < beta && j < beta) energy += 0.5 * (bb(coulomb) - bb(exchange));
      if (i < alpha && j < beta) energy += ab(coulomb);
    }
  return energy;
}

// With every occupied orbital active, a Hartree-Fock reference and negligible
// regularization, the reference energy in H_eff is E_HF + E_MP2. The MP2
// calculator shares only the SCF and integral layers with this code.
TEST(DsrgPT2Test, ReproducesMp2ForHartreeFockReference) {
  auto scf = ScfSolverFactory::create();
  // MP2 uses the SCF orbital energies, so agreement tracks SCF convergence.
  scf->settings().set("convergence_threshold", 1e-9);
  scf->settings().set("enable_gdm", false);
  auto [E_hf, wfn_hf] =
      scf->run(testing::create_water_structure(), 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();
  const std::size_t norb = orbitals->get_num_molecular_orbitals();
  const auto [na, nb] = wfn_hf->get_active_num_electrons();
  ASSERT_EQ(na, nb);
  std::vector<std::size_t> occupied(na), window(norb);
  std::iota(occupied.begin(), occupied.end(), std::size_t{0});
  std::iota(window.begin(), window.end(), std::size_t{0});

  auto reference = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          qcd::Configuration::from_spin_half_string(std::string(na, '2')),
          testing::with_active_space(orbitals, occupied, {})));
  auto ham = HamiltonianConstructorFactory::create();
  auto constructor =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  constructor->settings().set("flow_parameter", 1e6);
  const auto h_eff = constructor->run(
      reference, ham->run(testing::with_active_space(orbitals, window, {})),
      testing::restricted_index_set(norb, occupied));
  ASSERT_TRUE(h_eff->is_restricted());
  const int m = static_cast<int>(na);
  const double E_downfold = determinant_energy(*h_eff, m, m);

  auto ansatz = std::make_shared<qcd::Ansatz>(*ham->run(orbitals), *wfn_hf);
  auto [E_mp2, mp2_ket, mp2_bra] =
      DynamicalCorrelationCalculatorFactory::create("qdk_mp2_calculator")
          ->run(ansatz);
  EXPECT_LT(E_mp2, E_hf - 1e-3);
  EXPECT_NEAR(E_downfold, E_mp2, 1e-9);
}

// The unrestricted counterpart: for a UHF doublet with core orbital 0 folded,
// the reference energy in H_eff is the UMP2 energy, also after rotating each
// spin's kept occupied orbitals and virtuals differently.
TEST(DsrgPT2Test, ReproducesUmp2ForUnrestrictedDoublet) {
  auto scf = ScfSolverFactory::create();
  scf->settings().set("convergence_threshold", 1e-9);
  scf->settings().set("enable_gdm", false);
  auto [E_uhf, wfn_uhf] =
      scf->run(testing::create_water_structure(), 1, 2, "sto-3g");
  const auto orbitals = wfn_uhf->get_orbitals();
  ASSERT_TRUE(orbitals->is_unrestricted());
  const int norb = static_cast<int>(orbitals->get_num_molecular_orbitals());
  const auto [na, nb] = wfn_uhf->get_active_num_electrons();
  ASSERT_EQ(na, nb + 1);
  ASSERT_GE(norb, static_cast<int>(na) + 2);
  const int alpha_count = static_cast<int>(na),
            beta_count = static_cast<int>(nb);
  const auto occupation =
      qcd::Configuration::from_spin_half_string(std::string(nb, '2') + 'u');
  std::vector<std::size_t> occupied(na), kept(na - 1), window(norb);
  std::iota(occupied.begin(), occupied.end(), std::size_t{0});
  std::iota(kept.begin(), kept.end(), std::size_t{1});
  std::iota(window.begin(), window.end(), std::size_t{0});

  auto ham = HamiltonianConstructorFactory::create();
  auto h_full = ham->run(orbitals);
  auto ansatz = std::make_shared<qcd::Ansatz>(*h_full, *wfn_uhf);
  const double E_ump2 = std::get<0>(
      DynamicalCorrelationCalculatorFactory::create("qdk_mp2_calculator")
          ->run(ansatz));
  EXPECT_LT(E_ump2, E_uhf - 1e-3);

  // Folding the singly occupied orbital (index na - 1) must be rejected.
  const std::vector<std::size_t> missing_singly_occupied{1, 2, 3};
  EXPECT_THROW(
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(wfn_uhf, h_full,
                testing::unrestricted_index_set(norb, missing_singly_occupied,
                                                missing_singly_occupied)),
      std::invalid_argument);

  const auto downfolded_energy =
      [&](const std::shared_ptr<qcd::Orbitals>& basis, bool expect_energies) {
        auto reference = std::make_shared<qcd::Wavefunction>(
            std::make_unique<qcd::StateVectorContainer>(
                occupation, testing::with_active_space(basis, occupied, {})));
        auto constructor =
            EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
        constructor->settings().set("flow_parameter", 1e6);
        const auto h_eff = constructor->run(
            reference, ham->run(testing::with_active_space(basis, window, {})),
            testing::unrestricted_index_set(norb, kept, kept));
        EXPECT_TRUE(h_eff->is_unrestricted());
        EXPECT_EQ(h_eff->get_orbitals()->has_energies(), expect_energies);
        return determinant_energy(*h_eff, alpha_count - 1, beta_count - 1);
      };
  EXPECT_NEAR(downfolded_energy(orbitals, true), E_ump2, 1e-9);

  const auto givens = [norb](int first, int second, double angle) {
    Eigen::MatrixXd rotation = Eigen::MatrixXd::Identity(norb, norb);
    rotation(first, first) = rotation(second, second) = std::cos(angle);
    rotation(first, second) = -std::sin(angle);
    rotation(second, first) = std::sin(angle);
    return rotation;
  };
  const auto coefficients = orbitals->coefficients();
  const auto alpha = qcd::axes::alpha(), beta = qcd::axes::beta();
  const Eigen::MatrixXd rotated_alpha =
      coefficients->block({alpha, alpha}) * givens(1, 3, 0.3) *
      givens(alpha_count, alpha_count + 1, 0.5);
  const Eigen::MatrixXd rotated_beta =
      coefficients->block({beta, beta}) * givens(1, 2, -0.2) *
      givens(alpha_count, alpha_count + 1, 0.25);
  EXPECT_NEAR(
      downfolded_energy(
          std::make_shared<qcd::Orbitals>(
              rotated_alpha, rotated_beta, std::nullopt, std::nullopt,
              orbitals->get_overlap_matrix(), orbitals->get_basis_set()),
          false),
      E_ump2, 1e-9);
}

TEST(DsrgPT2Test, RejectsWindowCoreThatIsNotTheReferenceCore) {
  auto [E_hf, wfn_hf] = ScfSolverFactory::create()->run(
      testing::create_water_structure(), 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();
  const std::size_t norb = orbitals->get_num_molecular_orbitals();
  const std::vector<std::size_t> core = {0, 1, 2}, active = {3, 4},
                                 window = {3, 4, 5};
  auto ham = HamiltonianConstructorFactory::create();
  auto [E_cas, reference] =
      MultiConfigurationCalculatorFactory::create("macis_cas")
          ->run(ham->run(testing::with_active_space(orbitals, active, core)), 2,
                2);
  // The window core drops orbital 2, which is reference core outside W.
  auto h_window =
      ham->run(testing::with_active_space(orbitals, window, {0, 1}));
  EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                   ->run(reference, h_window,
                         testing::restricted_index_set(norb, active)),
               std::invalid_argument);
}

void expect_same_index_set(
    const std::shared_ptr<const qcd::SymmetryBlockedIndexSet>& actual,
    const std::shared_ptr<const qcd::SymmetryBlockedIndexSet>& expected) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(expected, nullptr);
  EXPECT_EQ(*actual->symmetries(), *expected->symmetries());
  EXPECT_EQ(actual->extents(), expected->extents());
  for (const auto& label : {qcd::axes::alpha(), qcd::axes::beta()})
    EXPECT_TRUE(
        std::ranges::equal(actual->indices(label), expected->indices(label)));
}

TEST(DsrgPT2Test, DownfoldsFullWindowHfReferenceDirectly) {
  auto [E_hf, wfn_hf] = ScfSolverFactory::create()->run(
      testing::create_water_structure(), 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();
  const std::size_t norb = orbitals->get_num_molecular_orbitals();
  const std::vector<std::size_t> core = {0, 1, 2, 3}, kept = {4, 5};
  auto h_full = HamiltonianConstructorFactory::create()->run(orbitals);
  const auto p_indices = testing::restricted_index_set(norb, kept);

  auto sliced_ref = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          qcd::Configuration::from_spin_half_string("20"),
          testing::with_active_space(orbitals, kept, core)));

  auto direct = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                    ->run(wfn_hf, h_full, p_indices);
  auto expected = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                      ->run(sliced_ref, h_full, p_indices);

  EXPECT_TRUE(direct->is_restricted());
  ASSERT_TRUE(direct->get_orbitals()->has_energies());
  EXPECT_EQ(direct->get_orbitals()->energies()->block({qcd::axes::alpha()}),
            orbitals->energies()->block({qcd::axes::alpha()}));
  expect_same_index_set(direct->get_orbitals()->active_indices(), p_indices);
  expect_same_index_set(direct->get_orbitals()->inactive_indices(),
                        testing::restricted_index_set(norb, core));
  EXPECT_NEAR(direct->get_core_energy(), expected->get_core_energy(), 1e-12);
  EXPECT_LT(max_abs(std::get<0>(direct->get_one_body_integrals()) -
                    std::get<0>(expected->get_one_body_integrals())),
            1e-12);
  EXPECT_LT(max_abs(std::get<0>(direct->get_two_body_integrals()) -
                    std::get<0>(expected->get_two_body_integrals())),
            1e-12);
}

TEST(DsrgPT2Test, RemapsAndEmbedsInterleavedOrbitalsWithExactFermiSign) {
  // Correlated state on {1, 3} with single excitations ("20" + "du" + "ud" +
  // "02"), so moving an occupied orbital at index 2 between 1 and 3 flips the
  // relative sign of "du" and "ud".
  constexpr int norb = 6;
  const auto window_indices =
      testing::restricted_index_set(norb, {0, 1, 2, 3, 4, 5});
  const auto empty_indices = testing::restricted_index_set(norb, {});

  Eigen::MatrixXd one_body(norb, norb);
  for (int p = 0; p < norb; ++p) {
    for (int q = 0; q < norb; ++q)
      one_body(p, q) = 0.06 * (std::cos(p + 2.0 * q) + std::cos(q + 2.0 * p));
    one_body(p, p) += -2.5 + 1.1 * p;
  }
  Eigen::VectorXd two_body(dsrg::n4(norb));
  const auto pair = [](int p, int q) {
    return std::min(p, q) * norb + std::max(p, q);
  };
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q)
      for (int r = 0; r < norb; ++r)
        for (int s = 0; s < norb; ++s) {
          const int left = pair(p, q), right = pair(r, s);
          two_body(qdk::chemistry::utils::index4(p, q, r, s, norb)) =
              0.04 * std::cos(0.41 * std::min(left, right) +
                              0.17 * std::max(left, right));
        }
  auto h_window = std::make_shared<qcd::Hamiltonian>(
      std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
          one_body, two_body,
          std::make_shared<qcd::ModelOrbitals>(window_indices, empty_indices),
          0.25, Eigen::MatrixXd::Zero(0, 0)));

  Eigen::VectorXd ci(4);
  ci << 0.8, 0.35, 0.35, -0.3391164991562634;
  ci.normalize();

  // Reference 1: active {1, 3}, core {0, 2}, target P = {1, 2, 3, 4}
  // (embeds interleaved core 2 and virtual 4).
  const auto small_active = testing::restricted_index_set(norb, {1, 3});
  const auto small_core = testing::restricted_index_set(norb, {0, 2});
  const auto large_p = testing::restricted_index_set(norb, {1, 2, 3, 4});
  const auto large_core = testing::restricted_index_set(norb, {0});

  auto ref_small = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          ci,
          std::vector<qcd::Configuration>{
              qcd::Configuration::from_spin_half_string("20"),
              qcd::Configuration::from_spin_half_string("du"),
              qcd::Configuration::from_spin_half_string("ud"),
              qcd::Configuration::from_spin_half_string("02")},
          std::make_shared<qcd::ModelOrbitals>(small_active, small_core)));

  // Equivalent explicitly embedded reference on {1, 2, 3, 4} with core {0}:
  // inserting orbital 2 past orbital 1 negates "du" (1 beta below 2) and "ud"
  // (1 alpha below 2), while "20" (1+1=2) and "02" (0+0=0) keep +1.
  Eigen::VectorXd ci_embedded(4);
  ci_embedded << ci[0], -ci[1], -ci[2], ci[3];
  auto ref_large = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          ci_embedded,
          std::vector<qcd::Configuration>{
              qcd::Configuration::from_spin_half_string("2200"),
              qcd::Configuration::from_spin_half_string("d2u0"),
              qcd::Configuration::from_spin_half_string("u2d0"),
              qcd::Configuration::from_spin_half_string("0220")},
          std::make_shared<qcd::ModelOrbitals>(large_p, large_core)));

  // 1) Superset A_ref ⊂ P: ref_small -> large_p matches ref_large -> large_p.
  auto embedded_eff =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_small, h_window, large_p);
  auto exact_large =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_large, h_window, large_p);
  expect_same_index_set(embedded_eff->get_orbitals()->active_indices(),
                        large_p);
  expect_same_index_set(embedded_eff->get_orbitals()->inactive_indices(),
                        large_core);
  EXPECT_NEAR(embedded_eff->get_core_energy(), exact_large->get_core_energy(),
              1e-12);
  EXPECT_LT(max_abs(std::get<0>(embedded_eff->get_one_body_integrals()) -
                    std::get<0>(exact_large->get_one_body_integrals())),
            1e-12);
  EXPECT_LT(max_abs(std::get<0>(embedded_eff->get_two_body_integrals()) -
                    std::get<0>(exact_large->get_two_body_integrals())),
            1e-12);

  // 2) Subset P ⊂ A_ref with unentangled interleaved core 2 & virtual 4:
  // ref_large -> small_active matches ref_small -> small_active.
  auto sliced_eff =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_large, h_window, small_active);
  auto exact_small =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_small, h_window, small_active);
  expect_same_index_set(sliced_eff->get_orbitals()->active_indices(),
                        small_active);
  expect_same_index_set(sliced_eff->get_orbitals()->inactive_indices(),
                        small_core);
  EXPECT_NEAR(sliced_eff->get_core_energy(), exact_small->get_core_energy(),
              1e-12);
  EXPECT_LT(max_abs(std::get<0>(sliced_eff->get_one_body_integrals()) -
                    std::get<0>(exact_small->get_one_body_integrals())),
            1e-12);
  EXPECT_LT(max_abs(std::get<0>(sliced_eff->get_two_body_integrals()) -
                    std::get<0>(exact_small->get_two_body_integrals())),
            1e-12);

  // 3) Mixed overlap: ref_large (active {1,2,3,4}, core {0}) -> P = {0,1,3,5}
  // drops unentangled core 2 & virtual 4 while embedding core 0 & virtual 5.
  const auto mixed_p = testing::restricted_index_set(norb, {0, 1, 3, 5});
  const auto mixed_core = testing::restricted_index_set(norb, {2});
  auto ref_mixed = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          ci,
          std::vector<qcd::Configuration>{
              qcd::Configuration::from_spin_half_string("2200"),
              qcd::Configuration::from_spin_half_string("2du0"),
              qcd::Configuration::from_spin_half_string("2ud0"),
              qcd::Configuration::from_spin_half_string("2020")},
          std::make_shared<qcd::ModelOrbitals>(mixed_p, mixed_core)));
  auto mixed_eff =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_large, h_window, mixed_p);
  auto exact_mixed =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
          ->run(ref_mixed, h_window, mixed_p);
  expect_same_index_set(mixed_eff->get_orbitals()->active_indices(), mixed_p);
  expect_same_index_set(mixed_eff->get_orbitals()->inactive_indices(),
                        mixed_core);
  EXPECT_NEAR(mixed_eff->get_core_energy(), exact_mixed->get_core_energy(),
              1e-12);
  EXPECT_LT(max_abs(std::get<0>(mixed_eff->get_one_body_integrals()) -
                    std::get<0>(exact_mixed->get_one_body_integrals())),
            1e-12);
  EXPECT_LT(max_abs(std::get<0>(mixed_eff->get_two_body_integrals()) -
                    std::get<0>(exact_mixed->get_two_body_integrals())),
            1e-12);
}

TEST(DsrgPT2Test, RejectsFoldingCorrelatedOrSinglyOccupiedOrbitals) {
  constexpr int norb = 4;
  const auto window_indices = testing::restricted_index_set(norb, {0, 1, 2, 3});
  const auto empty_indices = testing::restricted_index_set(norb, {});
  const auto cas_indices = testing::restricted_index_set(norb, {0, 1});
  const auto subset_p = testing::restricted_index_set(norb, {0});
  auto h_window = std::make_shared<qcd::Hamiltonian>(
      std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
          Eigen::Vector4d(-2.0, -0.5, 1.0, 2.0).asDiagonal(),
          Eigen::VectorXd::Zero(dsrg::n4(norb)),
          std::make_shared<qcd::ModelOrbitals>(window_indices, empty_indices),
          0.0, Eigen::MatrixXd::Zero(0, 0)));

  // Correlated orbital 1 varies across determinants ("20" vs "02").
  Eigen::VectorXd ci(2);
  ci << 0.8, -0.6;
  auto correlated_ref = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          ci,
          std::vector<qcd::Configuration>{
              qcd::Configuration::from_spin_half_string("20"),
              qcd::Configuration::from_spin_half_string("02")},
          std::make_shared<qcd::ModelOrbitals>(cas_indices, empty_indices)));
  EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                   ->run(correlated_ref, h_window, subset_p),
               std::invalid_argument);

  // Singly occupied orbital 1 ("2u") cannot be folded into spin-symmetric Q.
  auto open_shell_ref = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          qcd::Configuration::from_spin_half_string("2u"),
          std::make_shared<qcd::ModelOrbitals>(cas_indices, empty_indices)));
  EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                   ->run(open_shell_ref, h_window, subset_p),
               std::invalid_argument);

  // Empty P-space is rejected.
  EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                   ->run(open_shell_ref, h_window, empty_indices),
               std::invalid_argument);
}

TEST(DsrgPT2Test, FactoryRegistration) {
  const auto available = EffectiveHamiltonianConstructorFactory::available();
  EXPECT_NE(std::find(available.begin(), available.end(), "qdk_dsrg_pt2"),
            available.end());

  auto ctor = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  ASSERT_NE(ctor, nullptr);
  EXPECT_EQ(ctor->name(), "qdk_dsrg_pt2");
  EXPECT_EQ(ctor->type_name(), "effective_hamiltonian_constructor");
}

TEST(DsrgPT2Test, SettingsKnobs) {
  auto ctor = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  auto& settings = ctor->settings();
  EXPECT_DOUBLE_EQ(settings.get<double>("flow_parameter"), 0.5);
  EXPECT_TRUE(settings.get<bool>("include_three_body_cumulant"));
  settings.set("include_three_body_cumulant", false);
  EXPECT_FALSE(settings.get<bool>("include_three_body_cumulant"));
  EXPECT_ANY_THROW(settings.set("flow_parameter", -1.0));

  auto invalid = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  EXPECT_THROW(invalid->run(nullptr, nullptr,
                            testing::restricted_index_set(
                                1, std::vector<std::size_t>{0})),
               std::invalid_argument);
}

TEST(DsrgPT2Test, IncludeThreeBodyCumulantSettingControlsLambda3) {
  // On a correlated CAS(4,4) reference with nonzero lambda_3, neglecting
  // lambda_3 shifts only the scalar of H_eff, leaving the one- and two-body
  // blocks unchanged; a single-determinant reference is completely unchanged.
  const auto window = make_window(1, 2);
  const int norb = window.norb;
  std::vector<qcd::Configuration> determinants;
  for (const auto* occupations :
       {"2200", "2020", "2002", "0220", "0202", "0022"})
    determinants.push_back(
        qcd::Configuration::from_spin_half_string(occupations));
  Eigen::VectorXd coeffs(determinants.size());
  coeffs << 0.9, -0.25, 0.2, 0.15, -0.1, 0.05;
  coeffs.normalize();

  for (const bool unrestricted : {false, true}) {
    const auto idx = [&](const std::vector<std::size_t>& orbitals) {
      return unrestricted
                 ? testing::unrestricted_index_set(norb, orbitals, orbitals)
                 : testing::restricted_index_set(norb, orbitals);
    };
    const auto p_idx = idx({1, 2, 3, 4});
    const auto core_idx = idx({0});
    const auto win_idx = idx({0, 1, 2, 3, 4, 5, 6});
    auto ref = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            coeffs, determinants,
            std::make_shared<qcd::ModelOrbitals>(p_idx, core_idx)));
    auto det_ref = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            qcd::Configuration::from_spin_half_string("2200"),
            std::make_shared<qcd::ModelOrbitals>(p_idx, core_idx)));
    const Eigen::MatrixXd empty_fock = Eigen::MatrixXd::Zero(0, 0);
    auto h_win =
        unrestricted
            ? std::make_shared<qcd::Hamiltonian>(
                  std::make_unique<
                      qcd::CanonicalFourCenterHamiltonianContainer>(
                      window.one_body, window.one_body, window.two_body,
                      window.two_body, window.two_body,
                      std::make_shared<qcd::ModelOrbitals>(win_idx), 0.3,
                      empty_fock, empty_fock))
            : std::make_shared<qcd::Hamiltonian>(
                  std::make_unique<
                      qcd::CanonicalFourCenterHamiltonianContainer>(
                      window.one_body, window.two_body,
                      std::make_shared<qcd::ModelOrbitals>(win_idx), 0.3,
                      empty_fock));

    auto full_ctor =
        EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
    auto no_cu3_ctor =
        EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
    no_cu3_ctor->settings().set("include_three_body_cumulant", false);
    const auto h_full = full_ctor->run(ref, h_win, p_idx);
    const auto h_no_cu3 = no_cu3_ctor->run(ref, h_win, p_idx);

    EXPECT_GT(std::abs(h_full->get_core_energy() - h_no_cu3->get_core_energy()),
              1e-6);
    EXPECT_EQ(std::get<0>(h_full->get_one_body_integrals()),
              std::get<0>(h_no_cu3->get_one_body_integrals()));
    EXPECT_EQ(std::get<1>(h_full->get_one_body_integrals()),
              std::get<1>(h_no_cu3->get_one_body_integrals()));
    EXPECT_EQ(std::get<0>(h_full->get_two_body_integrals()),
              std::get<0>(h_no_cu3->get_two_body_integrals()));
    EXPECT_EQ(std::get<1>(h_full->get_two_body_integrals()),
              std::get<1>(h_no_cu3->get_two_body_integrals()));
    EXPECT_EQ(std::get<2>(h_full->get_two_body_integrals()),
              std::get<2>(h_no_cu3->get_two_body_integrals()));

    const auto d_full =
        EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
            ->run(det_ref, h_win, p_idx);
    auto d_no_cu3_ctor =
        EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
    d_no_cu3_ctor->settings().set("include_three_body_cumulant", false);
    const auto d_no_cu3 = d_no_cu3_ctor->run(det_ref, h_win, p_idx);
    EXPECT_DOUBLE_EQ(d_full->get_core_energy(), d_no_cu3->get_core_energy());
    EXPECT_EQ(std::get<0>(d_full->get_one_body_integrals()),
              std::get<0>(d_no_cu3->get_one_body_integrals()));
    EXPECT_EQ(std::get<1>(d_full->get_two_body_integrals()),
              std::get<1>(d_no_cu3->get_two_body_integrals()));
  }
}

TEST(DsrgPT2Test, RejectsSpinDependentReferenceActiveSpace) {
  const auto orbitals =
      std::get<1>(ScfSolverFactory::create()->run(
                      testing::create_water_structure(), 1, 2, "sto-3g"))
          ->get_orbitals();
  const size_t norb = orbitals->get_num_molecular_orbitals();
  ASSERT_EQ(norb, 7);
  const Eigen::MatrixXd alpha =
      orbitals->coefficients()->block({qcd::axes::alpha(), qcd::axes::alpha()});
  const Eigen::MatrixXd beta =
      orbitals->coefficients()->block({qcd::axes::beta(), qcd::axes::beta()});
  const auto with_active = [&](const std::vector<size_t>& active_alpha,
                               const std::vector<size_t>& active_beta) {
    return std::make_shared<qcd::Orbitals>(
        alpha, beta, std::nullopt, std::nullopt, orbitals->get_overlap_matrix(),
        orbitals->get_basis_set(),
        testing::unrestricted_index_set(norb, active_alpha, active_beta),
        testing::unrestricted_index_set(norb, {}, {}));
  };
  auto window = HamiltonianConstructorFactory::create()->run(
      with_active({0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5, 6}));
  qcd::Wavefunction::DeterminantVector determinants{
      qcd::Configuration::from_spin_half_string("2222ud")};
  auto reference = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          Eigen::VectorXd(Eigen::VectorXd::Ones(1)), determinants,
          with_active({0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 6})));

  const std::vector<size_t> kept{3, 4, 5, 6};
  try {
    EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
        ->run(reference, window,
              testing::unrestricted_index_set(norb, kept, kept));
    FAIL() << "Expected a spin-dependent active space error";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what())
                  .find("the reference active space must select the same "
                        "orbitals in both spin channels"),
              std::string::npos);
  }
}

TEST(DsrgPT2Test, AcceptsLocalizedOrbitalReference) {
  auto water = testing::create_water_structure();
  auto scf = ScfSolverFactory::create();
  auto [E_hf, wfn_hf] = scf->run(water, 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();

  const std::vector<std::size_t> P = {3, 4};
  const std::vector<std::size_t> core = {0, 1, 2};
  const std::vector<std::size_t> window = {3, 4, 5, 6};
  const std::vector<std::size_t> virtuals = {5, 6};
  const int norb = static_cast<int>(orbitals->get_num_molecular_orbitals());

  auto localizer = LocalizerFactory::create("qdk_pipek_mezey");
  auto localized = localizer->run(wfn_hf, virtuals, virtuals);
  const auto localized_orbitals = localized->get_orbitals();
  ASSERT_TRUE(localized_orbitals->is_restricted());

  const auto& canonical_coeffs =
      orbitals->coefficients()->block({qcd::axes::alpha(), qcd::axes::alpha()});
  const auto& localized_coeffs = localized_orbitals->coefficients()->block(
      {qcd::axes::alpha(), qcd::axes::alpha()});
  ASSERT_GT((localized_coeffs - canonical_coeffs).norm(), 1e-6);
  for (std::size_t p : P)
    EXPECT_NEAR((localized_coeffs.col(p) - canonical_coeffs.col(p))
                    .cwiseAbs()
                    .maxCoeff(),
                0.0, 1e-10);

  auto ham = HamiltonianConstructorFactory::create();
  const auto P_set = testing::restricted_index_set(norb, P);
  const auto downfold = [&](const std::shared_ptr<qcd::Orbitals>& basis) {
    auto reference = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            qcd::Configuration::from_spin_half_string("22"),
            testing::with_active_space(basis, P, core)));
    auto H_window = ham->run(testing::with_active_space(basis, window, core));
    return EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
        ->run(reference, H_window, P_set);
  };

  auto H_eff_localized = downfold(localized_orbitals);
  auto H_eff_canonical = downfold(orbitals);
  ASSERT_NE(H_eff_localized, nullptr);

  EXPECT_NEAR(H_eff_localized->get_core_energy(),
              H_eff_canonical->get_core_energy(), 1e-9);
  const auto [h_localized, h_localized_b] =
      H_eff_localized->get_one_body_integrals();
  const auto [h_canonical, h_canonical_b] =
      H_eff_canonical->get_one_body_integrals();
  ASSERT_EQ(h_localized.rows(), h_canonical.rows());
  EXPECT_NEAR((h_localized - h_canonical).cwiseAbs().maxCoeff(), 0.0, 1e-9);
  const auto& g_localized =
      std::get<0>(H_eff_localized->get_two_body_integrals());
  const auto& g_canonical =
      std::get<0>(H_eff_canonical->get_two_body_integrals());
  ASSERT_EQ(g_localized.size(), g_canonical.size());
  EXPECT_NEAR((g_localized - g_canonical).cwiseAbs().maxCoeff(), 0.0, 1e-9);
}

TEST(DsrgPT2Test, RejectsNonStateVectorReference) {
  auto water = testing::create_water_structure();
  auto scf = ScfSolverFactory::create();
  auto [E_hf, wfn_hf] = scf->run(water, 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();

  auto ham = HamiltonianConstructorFactory::create();
  auto H_hf = ham->run(orbitals);
  auto ansatz = std::make_shared<qcd::Ansatz>(*H_hf, *wfn_hf);
  auto [E_mp2, mp2_reference, bra] =
      DynamicalCorrelationCalculatorFactory::create("qdk_mp2_calculator")
          ->run(ansatz);
  ASSERT_NE(mp2_reference, nullptr);

  const int norb = static_cast<int>(orbitals->get_num_molecular_orbitals());
  auto H_window = ham->run(mp2_reference->get_orbitals());
  auto dsrg_ctor =
      EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  EXPECT_THROW(dsrg_ctor->run(mp2_reference, H_window,
                              testing::restricted_index_set(
                                  norb, std::vector<std::size_t>{4, 5})),
               std::invalid_argument);
}

TEST(DsrgPT2Test, AcceptsEmptyReferenceActiveSpaceWithZeroSizedRdm) {
  constexpr std::size_t norb = 4;
  Eigen::MatrixXd h1 = Eigen::MatrixXd::Zero(norb, norb);
  h1.diagonal() << -2.0, -1.0, 1.0, 2.0;
  h1(0, 2) = h1(2, 0) = 0.1;
  const Eigen::VectorXd g2 = Eigen::VectorXd::Zero(norb * norb * norb * norb);
  const Eigen::MatrixXd empty_fock = Eigen::MatrixXd::Zero(0, 0);

  for (const bool unrestricted : {false, true}) {
    const auto idx = [&](const std::vector<std::size_t>& orbitals) {
      return unrestricted
                 ? testing::unrestricted_index_set(norb, orbitals, orbitals)
                 : testing::restricted_index_set(norb, orbitals);
    };
    auto win_orbs = std::make_shared<qcd::ModelOrbitals>(idx({0, 1, 2, 3}));
    auto ref_orbs = std::make_shared<qcd::ModelOrbitals>(idx({}), idx({0, 1}));
    auto window = unrestricted
                      ? std::make_shared<qcd::Hamiltonian>(
                            std::make_unique<
                                qcd::CanonicalFourCenterHamiltonianContainer>(
                                h1, h1, g2, g2, g2, win_orbs, 0.0, empty_fock,
                                empty_fock))
                      : std::make_shared<qcd::Hamiltonian>(
                            std::make_unique<
                                qcd::CanonicalFourCenterHamiltonianContainer>(
                                h1, g2, win_orbs, 0.0, empty_fock));
    const qcd::Wavefunction::DeterminantVector dets{
        qcd::Configuration::from_spin_half_string("")};
    const Eigen::MatrixXd zero_rdm(0, 0);
    const Eigen::VectorXd coeffs(Eigen::VectorXd::Ones(1));
    std::unique_ptr<qcd::StateVectorContainer> container;
    if (unrestricted) {
      container = std::make_unique<qcd::StateVectorContainer>(
          coeffs, dets, ref_orbs, std::nullopt,
          std::optional<qcd::StateVectorContainer::MatrixVariant>{zero_rdm},
          std::optional<qcd::StateVectorContainer::MatrixVariant>{zero_rdm},
          std::nullopt, std::nullopt, std::nullopt, std::nullopt);
    } else {
      container = std::make_unique<qcd::StateVectorContainer>(
          coeffs, dets, ref_orbs,
          std::optional<qcd::StateVectorContainer::MatrixVariant>{zero_rdm},
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt);
    }
    auto reference = std::make_shared<qcd::Wavefunction>(std::move(container));
    auto default_ref = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            qcd::Configuration::from_spin_half_string(""), ref_orbs));

    for (const auto& ref : {reference, default_ref}) {
      auto h_eff =
          EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
              ->run(ref, window, idx({1, 2}));
      ASSERT_NE(h_eff, nullptr);
      EXPECT_TRUE(std::isfinite(h_eff->get_core_energy()));
      auto h_virt_only =
          EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
              ->run(ref, window, idx({0, 1, 2}));
      EXPECT_FALSE(h_virt_only->get_orbitals()->has_inactive_space());
    }
  }
}

// Lowest eigenvalue of `hamiltonian` in the (na, nb) sector by direct FCI over
// all spin-orbital determinants (even index = alpha, odd = beta).
double fci_ground_energy(const qcd::Hamiltonian& hamiltonian, int na, int nb) {
  const auto [ha, hb] = hamiltonian.get_one_body_integrals();
  const auto [aaaa, aabb, bbbb] = hamiltonian.get_two_body_integrals();
  const int m = static_cast<int>(ha.rows()), n_so = 2 * m;
  std::vector<std::uint64_t> basis;
  for (std::uint64_t mask = 0; mask < (std::uint64_t{1} << n_so); ++mask) {
    int ca = 0, cb = 0;
    for (int p = 0; p < m; ++p) {
      ca += static_cast<int>((mask >> (2 * p)) & 1u);
      cb += static_cast<int>((mask >> (2 * p + 1)) & 1u);
    }
    if (ca == na && cb == nb) basis.push_back(mask);
  }
  const int dim = static_cast<int>(basis.size());
  std::map<std::uint64_t, int> index;
  for (int i = 0; i < dim; ++i) index[basis[i]] = i;

  const auto apply_ladder = [](std::uint64_t mask, int so, bool create,
                               int& sign) -> std::optional<std::uint64_t> {
    const bool occ = ((mask >> so) & 1u) != 0;
    if (create == occ) return std::nullopt;
    if (std::popcount(mask & ((std::uint64_t{1} << so) - 1)) % 2 != 0)
      sign = -sign;
    return mask ^ (std::uint64_t{1} << so);
  };
  const auto chemist = [&](int p_so, int q_so, int r_so, int s_so) {
    const int sp = p_so & 1, sq = q_so & 1, sr = r_so & 1, ss = s_so & 1;
    if (sp != sq || sr != ss) return 0.0;
    const int p = p_so >> 1, q = q_so >> 1, r = r_so >> 1, s = s_so >> 1;
    if (sp == 0 && sr == 0)
      return aaaa[qdk::chemistry::utils::index4(p, q, r, s, m)];
    if (sp == 1 && sr == 1)
      return bbbb[qdk::chemistry::utils::index4(p, q, r, s, m)];
    if (sp == 0) return aabb[qdk::chemistry::utils::index4(p, q, r, s, m)];
    return aabb[qdk::chemistry::utils::index4(r, s, p, q, m)];
  };

  Eigen::MatrixXd hmat = Eigen::MatrixXd::Zero(dim, dim);
  for (int col = 0; col < dim; ++col) {
    const std::uint64_t ket = basis[col];
    hmat(col, col) += hamiltonian.get_core_energy();
    for (int p = 0; p < n_so; ++p)
      for (int q = 0; q < n_so; ++q) {
        if ((p & 1) != (q & 1)) continue;
        const double h_pq =
            (p & 1) == 0 ? ha(p >> 1, q >> 1) : hb(p >> 1, q >> 1);
        if (h_pq == 0.0) continue;
        int sign = 1;
        auto m1 = apply_ladder(ket, q, false, sign);
        if (!m1) continue;
        auto m2 = apply_ladder(*m1, p, true, sign);
        if (!m2) continue;
        hmat(index.at(*m2), col) += h_pq * sign;
      }
    for (int p = 0; p < n_so; ++p)
      for (int q = 0; q < n_so; ++q)
        for (int r = 0; r < n_so; ++r)
          for (int s = 0; s < n_so; ++s) {
            const double v = chemist(p, r, q, s);
            if (v == 0.0) continue;
            int sign = 1;
            auto m1 = apply_ladder(ket, r, false, sign);
            if (!m1) continue;
            auto m2 = apply_ladder(*m1, s, false, sign);
            if (!m2) continue;
            auto m3 = apply_ladder(*m2, q, true, sign);
            if (!m3) continue;
            auto m4 = apply_ladder(*m3, p, true, sign);
            if (!m4) continue;
            hmat(index.at(*m4), col) += 0.5 * v * sign;
          }
  }
  hmat = 0.5 * (hmat + hmat.transpose()).eval();
  return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(hmat).eigenvalues()(0);
}

TEST(DsrgPT2Test, DownfoldRunsEndToEndWaterAndMatchesMacisAndFci) {
  auto water = testing::create_water_structure();
  auto [E_hf, wfn_hf] = ScfSolverFactory::create()->run(water, 0, 1, "sto-3g");
  const auto orbitals = wfn_hf->get_orbitals();
  const std::vector<std::size_t> core = {0, 1, 2};
  const std::vector<std::size_t> active = {3, 4, 5};
  const std::vector<std::size_t> window = {3, 4, 5, 6};
  const auto p_set = testing::restricted_index_set(
      orbitals->get_num_molecular_orbitals(), active);

  auto ham = HamiltonianConstructorFactory::create();
  auto h_p = ham->run(testing::with_active_space(orbitals, active, core));
  auto h_window = ham->run(testing::with_active_space(orbitals, window, core));
  auto mc = MultiConfigurationCalculatorFactory::create("macis_cas");
  mc->settings().set("calculate_one_rdm", true);
  auto [E_bare, cas_ref] = mc->run(h_p, 2, 2);

  auto h_eff = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                   ->run(cas_ref, h_window, p_set);
  ASSERT_NE(h_eff, nullptr);
  auto [E_dsrg, wfn_dsrg] =
      MultiConfigurationCalculatorFactory::create("macis_cas")
          ->run(h_eff, 2, 2);

  EXPECT_TRUE(std::isfinite(E_dsrg));
  EXPECT_LT(E_dsrg, E_hf);
  EXPECT_LT(E_dsrg, E_bare);
  const auto& ge = std::get<0>(h_eff->get_two_body_integrals());
  const auto& gb = std::get<0>(h_p->get_two_body_integrals());
  EXPECT_GT((ge - gb).norm(), 1e-6);
  EXPECT_NEAR(E_dsrg, fci_ground_energy(*h_eff, 2, 2), 1e-9);

  auto bare = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
  bare->settings().set("flow_parameter", 0.0);
  auto h_zero = bare->run(cas_ref, h_window, p_set);
  EXPECT_NEAR(h_zero->get_core_energy(), h_p->get_core_energy(), 1e-12);
  EXPECT_LT(max_abs(std::get<0>(h_zero->get_one_body_integrals()) -
                    std::get<0>(h_p->get_one_body_integrals())),
            1e-12);
  EXPECT_LT(max_abs(std::get<0>(h_zero->get_two_body_integrals()) - gb), 1e-12);
}

TEST(DsrgPT2Test, RejectsMismatchedOrNonFiniteStoredOneRdms) {
  constexpr std::size_t norb = 4;
  Eigen::MatrixXd h1 = Eigen::MatrixXd::Zero(norb, norb);
  h1.diagonal() << -2.0, -1.0, 1.0, 2.0;
  const Eigen::VectorXd g2 = Eigen::VectorXd::Zero(norb * norb * norb * norb);
  const Eigen::MatrixXd empty_fock = Eigen::MatrixXd::Zero(0, 0);
  const qcd::Wavefunction::DeterminantVector dets{
      qcd::Configuration::from_spin_half_string("20")};

  // Unrestricted reference with a mismatched spin-traced 1-RDM or matching
  // spin-traced 1-RDM and mismatched spin-dependent 1-RDMs.
  {
    auto u_win = std::make_shared<qcd::ModelOrbitals>(
        testing::unrestricted_index_set(norb, {0, 1, 2, 3}, {0, 1, 2, 3}));
    auto u_ref = std::make_shared<qcd::ModelOrbitals>(
        testing::unrestricted_index_set(norb, {1, 2}, {1, 2}),
        testing::unrestricted_index_set(norb, {0}, {0}));
    auto window = std::make_shared<qcd::Hamiltonian>(
        std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
            h1, h1, g2, g2, g2, u_win, 0.0, empty_fock, empty_fock));
    const auto u_p = testing::unrestricted_index_set(norb, {1, 2}, {1, 2});
    Eigen::Matrix2d bad_traced;
    bad_traced << 1.5, 0.4, 0.4, 0.5;
    auto reference = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            Eigen::VectorXd(Eigen::VectorXd::Ones(1)), dets, u_ref,
            std::optional<qcd::StateVectorContainer::MatrixVariant>{
                Eigen::MatrixXd(bad_traced)},
            std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt));
    EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                     ->run(reference, window, u_p),
                 std::invalid_argument);

    Eigen::MatrixXd good_traced = Eigen::MatrixXd::Zero(2, 2);
    good_traced(0, 0) = 2.0;
    Eigen::MatrixXd bad_a = Eigen::MatrixXd::Zero(2, 2);
    Eigen::MatrixXd bad_b = Eigen::MatrixXd::Zero(2, 2);
    bad_a(0, 0) = 1.5;
    bad_b(0, 0) = 0.5;
    auto mismatched = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            Eigen::VectorXd(Eigen::VectorXd::Ones(1)), dets, u_ref,
            std::optional<qcd::StateVectorContainer::MatrixVariant>{
                good_traced},
            std::optional<qcd::StateVectorContainer::MatrixVariant>{bad_a},
            std::optional<qcd::StateVectorContainer::MatrixVariant>{bad_b},
            std::nullopt, std::nullopt, std::nullopt, std::nullopt));
    EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                     ->run(mismatched, window, u_p),
                 std::invalid_argument);

    Eigen::MatrixXd bogus_equal = Eigen::MatrixXd::Zero(2, 2);
    bogus_equal << 0.5, 0.2, 0.2, 0.5;
    auto equal_mismatched = std::make_shared<
        qcd::Wavefunction>(std::make_unique<qcd::StateVectorContainer>(
        Eigen::VectorXd(Eigen::VectorXd::Ones(1)), dets, u_ref,
        std::optional<qcd::StateVectorContainer::MatrixVariant>{good_traced},
        std::optional<qcd::StateVectorContainer::MatrixVariant>{bogus_equal},
        std::optional<qcd::StateVectorContainer::MatrixVariant>{bogus_equal},
        std::nullopt, std::nullopt, std::nullopt, std::nullopt));
    EXPECT_THROW(EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                     ->run(equal_mismatched, window, u_p),
                 std::invalid_argument);
  }

  // Restricted reference with NaN stored 1-RDM at flow = 0.
  {
    auto r_win = std::make_shared<qcd::ModelOrbitals>(
        testing::restricted_index_set(norb, {0, 1, 2, 3}));
    auto r_ref = std::make_shared<qcd::ModelOrbitals>(
        testing::restricted_index_set(norb, {1, 2}),
        testing::restricted_index_set(norb, {0}));
    auto window = std::make_shared<qcd::Hamiltonian>(
        std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
            h1, g2, r_win, 0.0, empty_fock));
    Eigen::MatrixXd nan_rdm = Eigen::MatrixXd::Constant(
        2, 2, std::numeric_limits<double>::quiet_NaN());
    auto non_finite = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            Eigen::VectorXd(Eigen::VectorXd::Ones(1)), dets, r_ref,
            std::optional<qcd::StateVectorContainer::MatrixVariant>{nan_rdm},
            std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt));
    auto bare = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
    bare->settings().set("flow_parameter", 0.0);
    EXPECT_THROW(bare->run(non_finite, window,
                           testing::restricted_index_set(norb, {1, 2})),
                 std::invalid_argument);
  }

  // Natural-orbital localizer outputs carry a placeholder determinant alongside
  // a fractional active 1-RDM and must be rejected, including at flow = 0.
  {
    auto [E_hf, wfn_hf] = ScfSolverFactory::create()->run(
        testing::create_water_structure(), 0, 1, "sto-3g");
    const auto orbs = wfn_hf->get_orbitals();
    const std::vector<std::size_t> core = {0, 1, 2}, cas = {3, 4, 5, 6};
    auto ham = HamiltonianConstructorFactory::create();
    auto mc = MultiConfigurationCalculatorFactory::create("macis_cas");
    mc->settings().set("calculate_one_rdm", true);
    auto [E_cas, cas_wfn] =
        mc->run(ham->run(testing::with_active_space(orbs, cas, core)), 2, 2);
    auto no_wfn = LocalizerFactory::create("qdk_natural_orbitals")
                      ->run(cas_wfn, cas, cas);
    auto no_orbs = no_wfn->get_orbitals();
    auto h_full = ham->run(
        testing::with_active_space(no_orbs, {0, 1, 2, 3, 4, 5, 6}, {}));
    for (const double flow : {0.5, 0.0}) {
      auto ctor =
          EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
      ctor->settings().set("flow_parameter", flow);
      EXPECT_THROW(ctor->run(no_wfn, h_full, no_orbs->active_indices()),
                   std::invalid_argument);
    }
  }

  // A spin-incomplete restricted CI vector with n_alpha == n_beta storing only
  // its exact spin-traced 1-RDM must be accepted even though Wavefunction
  // synthesizes equal half-traced per-spin blocks.
  {
    auto r_win = std::make_shared<qcd::ModelOrbitals>(
        testing::restricted_index_set(norb, {0, 1, 2, 3}));
    auto r_ref = std::make_shared<qcd::ModelOrbitals>(
        testing::restricted_index_set(norb, {1, 2, 3}),
        testing::restricted_index_set(norb, {0}));
    auto window = std::make_shared<qcd::Hamiltonian>(
        std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
            h1, g2, r_win, 0.0, empty_fock));
    const qcd::Wavefunction::DeterminantVector incomplete_dets{
        qcd::Configuration::from_spin_half_string("200"),
        qcd::Configuration::from_spin_half_string("ud0"),
        qcd::Configuration::from_spin_half_string("020")};
    Eigen::VectorXd coeffs(3);
    coeffs << 0.8, 0.5, 0.3;
    coeffs.normalize();
    const auto plain_container = std::make_unique<qcd::StateVectorContainer>(
        coeffs, incomplete_dets, r_ref);
    const auto expected_rdm = rdm_ns::reference_one_rdm(
        rdm_ns::remap_reference(*plain_container, {1, 2, 3}, {1, 2, 3}, {}));
    const Eigen::MatrixXd traced =
        Eigen::Map<const qdk::chemistry::utils::RowMatrix>(
            expected_rdm[0].data(), 3, 3) +
        Eigen::Map<const qdk::chemistry::utils::RowMatrix>(
            expected_rdm[1].data(), 3, 3);
    auto with_traced = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            coeffs, incomplete_dets, r_ref,
            std::optional<qcd::StateVectorContainer::MatrixVariant>{traced},
            std::nullopt));
    auto without_rdm = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(coeffs, incomplete_dets,
                                                    r_ref));
    const auto p_idx = testing::restricted_index_set(norb, {1, 2, 3});
    auto h_with = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
                      ->run(with_traced, window, p_idx);
    auto h_without =
        EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2")
            ->run(without_rdm, window, p_idx);
    EXPECT_DOUBLE_EQ(h_with->get_core_energy(), h_without->get_core_energy());
  }
}

TEST(DsrgPT2Test, ArbitraryOrbitalRelabelingIsCovariant) {
  constexpr int norb = 6;
  Eigen::MatrixXd h_a(norb, norb), h_b(norb, norb);
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q) {
      h_a(p, q) = 0.06 * std::sin(1.0 + p + q);
      h_b(p, q) = 0.05 * std::cos(0.7 + p + q);
    }
  h_a = 0.5 * (h_a + h_a.transpose()).eval();
  h_b = 0.5 * (h_b + h_b.transpose()).eval();
  h_a.diagonal() << -2.5, -0.4, 1.4, -1.8, 0.3, 2.2;
  h_b.diagonal() << -2.4, -0.3, 1.5, -1.7, 0.4, 2.3;
  const Eigen::Index size4 = dsrg::n4(norb);
  Eigen::VectorXd g_aa(size4), g_ab(size4), g_bb(size4);
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q)
      for (int r = 0; r < norb; ++r)
        for (int s = 0; s < norb; ++s) {
          const auto idx = qdk::chemistry::utils::index4(p, q, r, s, norb);
          const double sym = 0.03 * (std::cos(p + q) * std::cos(r + s) +
                                     0.5 * std::sin(p * q + r * s));
          g_aa[idx] = sym;
          g_ab[idx] = 1.1 * sym;
          g_bb[idx] = 0.9 * sym;
        }
  // Core = {0, 3}, active P = {1, 4}, virtual = {2, 5} interleaved, relabeled
  // by an arbitrary permutation (preserving active order: 1 -> 3, 4 -> 1 swaps
  // the two active orbitals as well).
  const std::array<int, norb> renamed{4, 3, 5, 2, 1, 0};
  Eigen::MatrixXd ph_a(norb, norb), ph_b(norb, norb);
  Eigen::VectorXd pg_aa(size4), pg_ab(size4), pg_bb(size4);
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q) {
      ph_a(renamed[p], renamed[q]) = h_a(p, q);
      ph_b(renamed[p], renamed[q]) = h_b(p, q);
      for (int r = 0; r < norb; ++r)
        for (int s = 0; s < norb; ++s) {
          const auto src = qdk::chemistry::utils::index4(p, q, r, s, norb);
          const auto dst = qdk::chemistry::utils::index4(
              renamed[p], renamed[q], renamed[r], renamed[s], norb);
          pg_aa[dst] = g_aa[src];
          pg_ab[dst] = g_ab[src];
          pg_bb[dst] = g_bb[src];
        }
    }
  const Eigen::MatrixXd empty_fock = Eigen::MatrixXd::Zero(0, 0);
  // Active indices {1, 4} map to {3, 1}, sorted as {1, 3} -> swapped order!
  const qcd::Wavefunction::DeterminantVector orig_dets{
      qcd::Configuration::from_spin_half_string("20"),
      qcd::Configuration::from_spin_half_string("02")};
  const qcd::Wavefunction::DeterminantVector perm_dets{
      qcd::Configuration::from_spin_half_string("02"),
      qcd::Configuration::from_spin_half_string("20")};
  Eigen::Vector2d coeffs(0.8, -0.6);

  for (const bool unrestricted : {false, true}) {
    const auto mk_idx = [&](const std::vector<std::size_t>& orbs) {
      return unrestricted ? testing::unrestricted_index_set(norb, orbs, orbs)
                          : testing::restricted_index_set(norb, orbs);
    };
    auto win_orig = unrestricted
                        ? std::make_shared<qcd::Hamiltonian>(
                              std::make_unique<
                                  qcd::CanonicalFourCenterHamiltonianContainer>(
                                  h_a, h_b, g_aa, g_ab, g_bb,
                                  std::make_shared<qcd::ModelOrbitals>(
                                      mk_idx({0, 1, 2, 3, 4, 5})),
                                  0.2, empty_fock, empty_fock))
                        : std::make_shared<qcd::Hamiltonian>(
                              std::make_unique<
                                  qcd::CanonicalFourCenterHamiltonianContainer>(
                                  h_a, g_aa,
                                  std::make_shared<qcd::ModelOrbitals>(
                                      mk_idx({0, 1, 2, 3, 4, 5})),
                                  0.2, empty_fock));
    auto win_perm = unrestricted
                        ? std::make_shared<qcd::Hamiltonian>(
                              std::make_unique<
                                  qcd::CanonicalFourCenterHamiltonianContainer>(
                                  ph_a, ph_b, pg_aa, pg_ab, pg_bb,
                                  std::make_shared<qcd::ModelOrbitals>(
                                      mk_idx({0, 1, 2, 3, 4, 5})),
                                  0.2, empty_fock, empty_fock))
                        : std::make_shared<qcd::Hamiltonian>(
                              std::make_unique<
                                  qcd::CanonicalFourCenterHamiltonianContainer>(
                                  ph_a, pg_aa,
                                  std::make_shared<qcd::ModelOrbitals>(
                                      mk_idx({0, 1, 2, 3, 4, 5})),
                                  0.2, empty_fock));
    const auto p_orig = mk_idx({1, 4}), p_perm = mk_idx({1, 3});
    auto ref_orig = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            Eigen::VectorXd(coeffs), orig_dets,
            std::make_shared<qcd::ModelOrbitals>(p_orig, mk_idx({0, 3}))));
    auto ref_perm = std::make_shared<qcd::Wavefunction>(
        std::make_unique<qcd::StateVectorContainer>(
            Eigen::VectorXd(coeffs), perm_dets,
            std::make_shared<qcd::ModelOrbitals>(p_perm, mk_idx({2, 4}))));

    for (const double flow : {0.0, 0.8}) {
      auto c1 = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
      auto c2 = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
      c1->settings().set("flow_parameter", flow);
      c2->settings().set("flow_parameter", flow);
      const auto h1 = c1->run(ref_orig, win_orig, p_orig);
      const auto h2 = c2->run(ref_perm, win_perm, p_perm);
      EXPECT_NEAR(h1->get_core_energy(), h2->get_core_energy(), 1e-12);
      const auto [o1a, o1b] = h1->get_one_body_integrals();
      const auto [o2a, o2b] = h2->get_one_body_integrals();
      for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q) {
          EXPECT_NEAR(o1a(p, q), o2a(1 - p, 1 - q), 1e-12);
          EXPECT_NEAR(o1b(p, q), o2b(1 - p, 1 - q), 1e-12);
        }
      const auto [t1aa, t1ab, t1bb] = h1->get_two_body_integrals();
      const auto [t2aa, t2ab, t2bb] = h2->get_two_body_integrals();
      for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q)
          for (int r = 0; r < 2; ++r)
            for (int s = 0; s < 2; ++s) {
              const auto i1 = qdk::chemistry::utils::index4(p, q, r, s, 2);
              const auto i2 =
                  qdk::chemistry::utils::index4(1 - p, 1 - q, 1 - r, 1 - s, 2);
              EXPECT_NEAR(t1aa[i1], t2aa[i2], 1e-12);
              EXPECT_NEAR(t1ab[i1], t2ab[i2], 1e-12);
              EXPECT_NEAR(t1bb[i1], t2bb[i2], 1e-12);
            }
    }
  }
}

TEST(DsrgPT2Test, UnrestrictedEmitSymmetrizesSameSpinIntegrals) {
  constexpr int norb = 4;
  Eigen::MatrixXd h1 = Eigen::MatrixXd::Zero(norb, norb);
  h1.diagonal() << -2.0, -0.5, 0.5, 2.0;
  Eigen::VectorXd aa = Eigen::VectorXd::Zero(dsrg::n4(norb));
  Eigen::VectorXd ab = Eigen::VectorXd::Zero(dsrg::n4(norb));
  Eigen::VectorXd bb = Eigen::VectorXd::Zero(dsrg::n4(norb));
  for (int p = 0; p < norb; ++p)
    for (int q = 0; q < norb; ++q)
      for (int r = 0; r < norb; ++r)
        for (int s = 0; s < norb; ++s) {
          const double base = 0.02 * std::cos(p + q + r + s);
          const double jitter =
              1e-14 * std::sin(1.0 + 3 * p + 7 * q + 11 * r + 17 * s);
          const auto idx = qdk::chemistry::utils::index4(p, q, r, s, norb);
          aa[idx] = base + jitter;
          ab[idx] = base;
          bb[idx] = base - jitter;
        }
  const auto win_idx =
      testing::unrestricted_index_set(norb, {0, 1, 2, 3}, {0, 1, 2, 3});
  const auto p_idx = testing::unrestricted_index_set(norb, {1, 2}, {1, 2});
  const auto core_idx = testing::unrestricted_index_set(norb, {0}, {0});
  auto window = std::make_shared<qcd::Hamiltonian>(
      std::make_unique<qcd::CanonicalFourCenterHamiltonianContainer>(
          h1, h1, aa, ab, bb, std::make_shared<qcd::ModelOrbitals>(win_idx),
          0.0, Eigen::MatrixXd::Zero(0, 0), Eigen::MatrixXd::Zero(0, 0)));
  auto reference = std::make_shared<qcd::Wavefunction>(
      std::make_unique<qcd::StateVectorContainer>(
          qcd::Configuration::from_spin_half_string("u0"),
          std::make_shared<qcd::ModelOrbitals>(p_idx, core_idx)));
  for (const double flow : {0.0, 0.5}) {
    auto ctor = EffectiveHamiltonianConstructorFactory::create("qdk_dsrg_pt2");
    ctor->settings().set("flow_parameter", flow);
    auto h_eff = ctor->run(reference, window, p_idx);
    const auto [out_aa, out_ab, out_bb] = h_eff->get_two_body_integrals();
    Eigen::VectorXd scratch;
    EXPECT_EQ(
        qcd::detail::fourfold_symmetrized(out_aa.data(), 2, scratch, "test"),
        out_aa.data());
    EXPECT_EQ(
        qcd::detail::reversal_symmetrized(out_ab.data(), 2, scratch, "test"),
        out_ab.data());
    EXPECT_EQ(
        qcd::detail::fourfold_symmetrized(out_bb.data(), 2, scratch, "test"),
        out_bb.data());
  }
}

}  // namespace
