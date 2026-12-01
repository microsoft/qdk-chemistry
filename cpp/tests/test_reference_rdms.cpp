// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <complex>
#include <memory>
#include <numeric>
#include <qdk/chemistry/algorithms/microsoft/reference_rdms.hpp>
#include <qdk/chemistry/data/orbitals.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ut_common.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

namespace rdm_ns = qdk::chemistry::algorithms::microsoft::reference_rdms;
using qdk::chemistry::data::Configuration;
using qdk::chemistry::data::StateVectorContainer;
using rdm_ns::ReferenceRdms;
using rdm_ns::spin_block_order;
using rdm_ns::SpinBlockOrder;
using rdm_ns::SpinBlocks;

// Densities of a reference over all of its modes.
ReferenceRdms prepare_reference_rdms(const StateVectorContainer& state,
                                     bool spin_average = false) {
  std::vector<std::size_t> modes(state.get_configuration_set().num_modes());
  std::iota(modes.begin(), modes.end(), std::size_t{0});
  return rdm_ns::prepare_reference_rdms(
      rdm_ns::remap_reference(state, modes, modes, {}), spin_average);
}

std::vector<double> spin_orbital_tensor(const SpinBlocks& blocks,
                                        std::size_t orbitals,
                                        std::size_t explicit_rank = 0) {
  if (blocks.empty()) return {};
  const std::size_t rank = explicit_rank ? explicit_rank : blocks.size() - 1,
                    axes = 2 * rank, spin_orbitals = 2 * orbitals;
  std::size_t dense_size = 1;
  for (std::size_t axis = 0; axis < axes; ++axis) dense_size *= spin_orbitals;
  std::vector<std::optional<SpinBlockOrder>> orders;
  for (std::size_t pattern = 0; pattern < (std::size_t{1} << axes); ++pattern) {
    std::vector<int> spins(axes);
    for (std::size_t axis = 0; axis < axes; ++axis)
      spins[axis] = static_cast<int>(pattern >> (axes - 1 - axis) & 1);
    auto order = spin_block_order(spins);
    if (order && order->beta >= blocks.size()) {
      for (int& spin : spins) spin = 1 - spin;
      order = spin_block_order(spins);
    }
    orders.push_back(std::move(order));
  }
  std::vector<double> dense(dense_size, 0.0);
  std::vector<std::size_t> index(axes);
  for (std::size_t element = 0; element < dense.size(); ++element) {
    std::size_t pattern = 0;
    for (std::size_t axis = axes, rest = element; axis-- > 0;
         rest /= spin_orbitals) {
      const std::size_t spin_orbital = rest % spin_orbitals;
      index[axis] = spin_orbital % orbitals;
      if (spin_orbital >= orbitals)
        pattern |= std::size_t{1} << (axes - 1 - axis);
    }
    const auto& order = orders[pattern];
    if (!order) continue;
    std::size_t offset = 0;
    for (const auto axis : order->axes)
      offset = offset * orbitals + index[axis];
    dense[element] = order->sign * blocks[order->beta][offset];
  }
  return dense;
}

std::unique_ptr<StateVectorContainer> make_state(
    const std::vector<std::string>& determinant_strings,
    const Eigen::VectorXd& coefficients, std::size_t active_orbitals,
    std::shared_ptr<qdk::chemistry::data::Orbitals> orbitals = nullptr) {
  std::vector<Configuration> determinants;
  determinants.reserve(determinant_strings.size());
  for (const auto& determinant : determinant_strings) {
    determinants.push_back(Configuration::from_spin_half_string(determinant));
  }
  if (orbitals == nullptr) {
    const int n = static_cast<int>(active_orbitals);
    orbitals = testing::create_test_orbitals(n, n);
  }
  return std::make_unique<StateVectorContainer>(coefficients, determinants,
                                                std::move(orbitals));
}

void expect_block_sizes(const SpinBlocks& blocks, std::size_t rank,
                        std::size_t orbitals) {
  ASSERT_EQ(blocks.size(), rank + 1);
  std::size_t size = 1;
  for (std::size_t axis = 0; axis < 2 * rank; ++axis) size *= orbitals;
  for (const auto& block : blocks) EXPECT_EQ(block.size(), size);
}

double tensor_at(const std::vector<double>& tensor, std::size_t dimension,
                 std::initializer_list<std::size_t> indices) {
  std::size_t offset = 0;
  for (const auto index : indices) {
    offset = offset * dimension + index;
  }
  return tensor.at(offset);
}

std::vector<std::size_t> occupied_modes(const std::string& determinant,
                                        bool alpha) {
  std::vector<std::size_t> modes;
  for (std::size_t mode = 0; mode < determinant.size(); ++mode) {
    const char occupation = determinant[mode];
    if (occupation == '2' || (alpha ? occupation == 'u' : occupation == 'd')) {
      modes.push_back(mode);
    }
  }
  return modes;
}

double two_particle_overlap(const Eigen::Matrix3d& rotation,
                            const std::vector<std::size_t>& old_modes,
                            const std::vector<std::size_t>& new_modes) {
  return rotation(old_modes[0], new_modes[0]) *
             rotation(old_modes[1], new_modes[1]) -
         rotation(old_modes[0], new_modes[1]) *
             rotation(old_modes[1], new_modes[0]);
}

std::vector<std::size_t> decode_indices(std::size_t flat, std::size_t dimension,
                                        std::size_t rank) {
  std::vector<std::size_t> indices(rank);
  for (std::size_t axis = rank; axis > 0; --axis) {
    indices[axis - 1] = flat % dimension;
    flat /= dimension;
  }
  return indices;
}

std::size_t encode_indices(const std::vector<std::size_t>& indices,
                           std::size_t dimension) {
  std::size_t flat = 0;
  for (const auto index : indices) flat = flat * dimension + index;
  return flat;
}

std::vector<double> rotate_tensor(const std::vector<double>& tensor,
                                  const Eigen::MatrixXd& rotation,
                                  std::size_t rank) {
  const std::size_t dimension = rotation.rows();
  std::size_t element_count = 1;
  for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
    element_count *= dimension;
  }
  auto result = tensor;
  for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
    std::vector<double> rotated(element_count, 0.0);
    for (std::size_t output = 0; output < element_count; ++output) {
      const auto output_indices = decode_indices(output, dimension, 2 * rank);
      for (std::size_t input_index = 0; input_index < dimension;
           ++input_index) {
        auto indices = output_indices;
        indices[axis] = input_index;
        rotated[output] += rotation(input_index, output_indices[axis]) *
                           result[encode_indices(indices, dimension)];
      }
    }
    result = std::move(rotated);
  }
  return result;
}

TEST(ReferenceRdmsTest, BuildsConsistentDensitiesFromTheCiExpansion) {
  const double coefficient = 1.0 / std::sqrt(2.0);
  Eigen::VectorXd coefficients(2);
  coefficients << coefficient, coefficient;
  auto state = make_state({"220", "202"}, coefficients, 3);

  const auto rdms = prepare_reference_rdms(*state);
  expect_block_sizes(rdms.one, 1, 3);
  expect_block_sizes(rdms.two, 2, 3);
  expect_block_sizes(rdms.two_cumulant, 2, 3);
  expect_block_sizes(rdms.three_cumulant, 3, 3);
  const auto one = spin_orbital_tensor(rdms.one, 3);
  const auto two = spin_orbital_tensor(rdms.two, 3);
  constexpr std::size_t spin_orbitals = 6;

  EXPECT_NEAR(tensor_at(one, spin_orbitals, {0, 0}), 1.0, 1e-14);
  EXPECT_NEAR(tensor_at(one, spin_orbitals, {1, 1}), 0.5, 1e-14);
  EXPECT_NEAR(tensor_at(one, spin_orbitals, {4, 4}), 0.5, 1e-14);
  EXPECT_NEAR(tensor_at(two, spin_orbitals, {0, 1, 0, 1}), 0.5, 1e-14);
  EXPECT_NEAR(tensor_at(two, spin_orbitals, {0, 3, 0, 3}), 1.0, 1e-14);

  for (std::size_t p = 0; p < spin_orbitals; ++p) {
    for (std::size_t r = 0; r < spin_orbitals; ++r) {
      double contraction = 0.0;
      for (std::size_t q = 0; q < spin_orbitals; ++q) {
        contraction += tensor_at(two, spin_orbitals, {p, q, r, q});
      }
      EXPECT_NEAR(contraction, 3.0 * tensor_at(one, spin_orbitals, {p, r}),
                  1e-14);
    }
  }
}

TEST(ReferenceRdmsTest, BuildsCumulantsFromSeQuantDensityDecompositions) {
  Eigen::VectorXd coefficients(9);
  for (Eigen::Index i = 0; i < coefficients.size(); ++i) {
    coefficients[i] = static_cast<double>(i + 1);
  }
  coefficients.normalize();
  auto state = make_state(
      {"220", "2ud", "u2d", "2du", "202", "ud2", "d2u", "du2", "022"},
      coefficients, 3);

  const auto rdms = prepare_reference_rdms(*state);
  constexpr std::size_t spin_orbitals = 6;
  EXPECT_NEAR(tensor_at(spin_orbital_tensor(rdms.two_cumulant, 3),
                        spin_orbitals, {0, 3, 2, 5}),
              -0.023822714681440427, 1e-14);
  EXPECT_NEAR(tensor_at(spin_orbital_tensor(rdms.three_cumulant, 3),
                        spin_orbitals, {0, 2, 3, 2, 0, 5}),
              0.002122758419594653, 1e-14);
}

TEST(ReferenceRdmsTest, RdmAndCumulantsTransformCovariantly) {
  const std::vector<std::string> determinants = {
      "220", "2ud", "u2d", "2du", "202", "ud2", "d2u", "du2", "022"};
  Eigen::VectorXd coefficients(9);
  for (Eigen::Index i = 0; i < coefficients.size(); ++i) {
    coefficients[i] = static_cast<double>(i + 1);
  }
  coefficients.normalize();

  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  rotation(1, 1) = 0.8;
  rotation(1, 2) = -0.6;
  rotation(2, 1) = 0.6;
  rotation(2, 2) = 0.8;
  Eigen::VectorXd rotated_coefficients = Eigen::VectorXd::Zero(9);
  for (std::size_t new_det = 0; new_det < determinants.size(); ++new_det) {
    const auto new_alpha = occupied_modes(determinants[new_det], true);
    const auto new_beta = occupied_modes(determinants[new_det], false);
    for (std::size_t old_det = 0; old_det < determinants.size(); ++old_det) {
      const auto old_alpha = occupied_modes(determinants[old_det], true);
      const auto old_beta = occupied_modes(determinants[old_det], false);
      rotated_coefficients[new_det] +=
          coefficients[old_det] *
          two_particle_overlap(rotation, old_alpha, new_alpha) *
          two_particle_overlap(rotation, old_beta, new_beta);
    }
  }

  const auto basis = testing::create_random_basis_set(3);
  const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  auto old_orbitals = std::make_shared<qdk::chemistry::data::Orbitals>(
      identity, std::nullopt, std::nullopt, basis);
  auto new_orbitals = std::make_shared<qdk::chemistry::data::Orbitals>(
      rotation, std::nullopt, std::nullopt, basis);
  const auto old_state =
      make_state(determinants, coefficients, 3, old_orbitals);
  const auto new_state =
      make_state(determinants, rotated_coefficients, 3, new_orbitals);
  const auto old_rdms = prepare_reference_rdms(*old_state);
  const auto new_rdms = prepare_reference_rdms(*new_state);

  Eigen::MatrixXd spin_rotation = Eigen::MatrixXd::Zero(6, 6);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    spin_rotation.block<3, 3>(3 * spin, 3 * spin) = rotation;
  }
  const auto check_covariance = [&](const SpinBlocks& old_blocks,
                                    const SpinBlocks& new_blocks,
                                    std::size_t rank) {
    const auto new_tensor = spin_orbital_tensor(new_blocks, 3);
    const auto expected =
        rotate_tensor(spin_orbital_tensor(old_blocks, 3), spin_rotation, rank);
    ASSERT_EQ(expected.size(), new_tensor.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(new_tensor[i], expected[i], 2e-13);
    }
  };
  check_covariance(old_rdms.one, new_rdms.one, 1);
  check_covariance(old_rdms.two, new_rdms.two, 2);
  check_covariance(old_rdms.two_cumulant, new_rdms.two_cumulant, 2);
  check_covariance(old_rdms.three_cumulant, new_rdms.three_cumulant, 3);
}

TEST(ReferenceRdmsTest, OmitsCumulantsForDeterminants) {
  Eigen::VectorXd coefficients(2);
  coefficients << std::nextafter(-1.0, 0.0), 0.0;
  auto state = make_state({"200000000000", "020000000000"}, coefficients, 12);

  const auto rdms = prepare_reference_rdms(*state);
  EXPECT_TRUE(rdms.two_cumulant.empty());
  EXPECT_TRUE(rdms.three_cumulant.empty());
  expect_block_sizes(rdms.one, 1, 12);
  EXPECT_DOUBLE_EQ(rdms.one[0][0], 1.0);
  expect_block_sizes(rdms.two, 2, 12);
}

TEST(ReferenceRdmsTest, MatchesForteTripletDeterminantDensities) {
  auto state = make_state({"uu"}, Eigen::VectorXd::Ones(1), 2);
  const auto rdms = prepare_reference_rdms(*state);
  const auto one = spin_orbital_tensor(rdms.one, 2);
  const auto two = spin_orbital_tensor(rdms.two, 2);
  constexpr std::size_t spin_orbitals = 4;

  for (std::size_t p = 0; p < spin_orbitals; ++p) {
    for (std::size_t q = 0; q < spin_orbitals; ++q) {
      const double forte_g1 = p == q && p < 2 ? 1.0 : 0.0;
      EXPECT_NEAR(tensor_at(one, spin_orbitals, {p, q}), forte_g1, 0.0);
      for (std::size_t r = 0; r < spin_orbitals; ++r) {
        for (std::size_t s = 0; s < spin_orbitals; ++s) {
          double forte_g2 = 0.0;
          if (p < 2 && q < 2 && r < 2 && s < 2) {
            forte_g2 =
                (p == r && q == s ? 1.0 : 0.0) - (p == s && q == r ? 1.0 : 0.0);
          }
          EXPECT_NEAR(tensor_at(two, spin_orbitals, {p, q, r, s}), forte_g2,
                      0.0);
        }
      }
    }
  }
  EXPECT_TRUE(rdms.two_cumulant.empty());
  EXPECT_TRUE(rdms.three_cumulant.empty());
}

TEST(ReferenceRdmsTest, AcceptsZeroPaddedConfigurationsBeyondBitsetCapacity) {
  auto state =
      make_state({"2" + std::string(127, '0')}, Eigen::VectorXd::Ones(1), 2);

  const auto rdms = prepare_reference_rdms(*state);
  expect_block_sizes(rdms.one, 1, 2);
  EXPECT_DOUBLE_EQ(rdms.one[0][0], 1.0);
  EXPECT_DOUBLE_EQ(rdms.one[1][0], 1.0);
}

TEST(ReferenceRdmsTest, AveragesDensitiesOverTheSpinMultiplet) {
  const auto densities = [](const std::vector<std::string>& determinants,
                            Eigen::VectorXd coefficients, bool spin_average) {
    coefficients.normalize();
    return prepare_reference_rdms(
        *make_state(determinants, coefficients, determinants.front().size()),
        spin_average);
  };
  const auto expect_equal = [](const SpinBlocks& actual,
                               const SpinBlocks& expected) {
    // An omitted cumulant vanishes.
    if (actual.empty() || expected.empty()) {
      for (const auto* blocks : {&actual, &expected})
        for (const auto& block : *blocks)
          for (double value : block) EXPECT_NEAR(value, 0.0, 1e-15);
      return;
    }
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t b = 0; b < actual.size(); ++b)
      for (std::size_t k = 0; k < actual[b].size(); ++k)
        EXPECT_NEAR(actual[b][k], expected[b][k], 1e-15);
  };
  const auto check_multiplet =
      [&](const std::vector<
          std::pair<std::vector<std::string>, Eigen::VectorXd>>& multiplet) {
        std::vector<ReferenceRdms> components;
        for (const auto& [determinants, coefficients] : multiplet)
          components.push_back(densities(determinants, coefficients, false));
        const auto high_spin =
            densities(multiplet[0].first, multiplet[0].second, true);
        const double weight = 1.0 / static_cast<double>(multiplet.size());
        for (const auto& [determinants, coefficients] : multiplet) {
          const auto rdms = densities(determinants, coefficients, true);
          for (const auto field : {&ReferenceRdms::one, &ReferenceRdms::two}) {
            SpinBlocks average = components[0].*field;
            for (std::size_t b = 0; b < average.size(); ++b)
              for (std::size_t k = 0; k < average[b].size(); ++k) {
                double sum = 0.0;
                for (const auto& component : components)
                  sum += (component.*field)[b][k];
                average[b][k] = weight * sum;
              }
            expect_equal(rdms.*field, average);
          }
          expect_equal(rdms.two_cumulant, high_spin.two_cumulant);
          expect_equal(rdms.three_cumulant, high_spin.three_cumulant);
        }
        return high_spin;
      };
  // The M_s = 1, 0 and -1 components of a two-electron triplet.
  const auto high_spin =
      check_multiplet({{{"uu"}, Eigen::VectorXd::Ones(1)},
                       {{"ud", "du"}, Eigen::Vector2d(1, -1)},
                       {{"dd"}, Eigen::VectorXd::Ones(1)}});
  // The ensemble cumulants differ from the vanishing ones of a determinant,
  // except the three-body cumulant. Spin-averaged cumulants store only
  // beta <= rank / 2.
  ASSERT_EQ(high_spin.two_cumulant.size(), 2u);
  const auto lambda2 = spin_orbital_tensor(high_spin.two_cumulant, 2, 2);
  EXPECT_NEAR(tensor_at(lambda2, 4, {0, 1, 0, 1}), 1.0 / 12.0, 1e-15);
  EXPECT_NEAR(tensor_at(lambda2, 4, {0, 3, 0, 3}), -1.0 / 12.0, 1e-15);
  EXPECT_TRUE(high_spin.three_cumulant.empty());

  // The M_s = 1/2 and -1/2 components of a correlated three-electron doublet
  // exercise rank-3 spin averaging with a nonzero three-body cumulant.
  const auto doublet = check_multiplet(
      {{{"2u0", "02u", "duu", "udu"}, Eigen::Vector4d(0.6, 0.5, 0.4, 0.4)},
       {{"2d0", "02d", "dud", "udd"}, Eigen::Vector4d(0.6, 0.5, 0.4, 0.4)}});
  ASSERT_EQ(doublet.three_cumulant.size(), 2u);
  double max_lambda3 = 0.0;
  for (const auto& block : doublet.three_cumulant)
    for (double value : block)
      max_lambda3 = std::max(max_lambda3, std::abs(value));
  EXPECT_GT(max_lambda3, 1e-2);

  // Skipping the three-body cumulant leaves 1-RDM, 2-RDM, and two-body
  // cumulant unchanged while omitting the three-body cumulant.
  {
    Eigen::Vector4d doublet_coeffs(0.6, 0.5, 0.4, 0.4);
    doublet_coeffs.normalize();
    auto state = make_state({"2u0", "02u", "duu", "udu"}, doublet_coeffs, 3);
    const auto mapped =
        rdm_ns::remap_reference(*state, {0, 1, 2}, {0, 1, 2}, {});
    for (const bool spin_average : {false, true}) {
      const auto full =
          rdm_ns::prepare_reference_rdms(mapped, spin_average, true);
      const auto no_cu3 =
          rdm_ns::prepare_reference_rdms(mapped, spin_average, false);
      EXPECT_EQ(no_cu3.one, full.one);
      EXPECT_EQ(no_cu3.two, full.two);
      EXPECT_EQ(no_cu3.two_cumulant, full.two_cumulant);
      EXPECT_TRUE(no_cu3.three_cumulant.empty());
    }
  }

  // The M_s = 3/2, 1/2, -1/2 and -3/2 components of a three-electron quartet.
  check_multiplet({{{"uuu"}, Eigen::VectorXd::Ones(1)},
                   {{"duu", "udu", "uud"}, Eigen::Vector3d(1, -1, 1)},
                   {{"ddu", "dud", "udd"}, Eigen::Vector3d(1, -1, 1)},
                   {{"ddd"}, Eigen::VectorXd::Ones(1)}});

  // A singlet is its own multiplet, and a closed-shell determinant keeps no
  // cumulants.
  const std::vector<std::string> cas = {"20", "ud", "du", "02"};
  const Eigen::Vector4d singlet(0.9, 0.3, 0.3, 0.9);
  const auto raw = densities(cas, singlet, false);
  const auto averaged = densities(cas, singlet, true);
  expect_equal(averaged.two, raw.two);
  ASSERT_EQ(averaged.three_cumulant.size(), 2u);
  expect_equal(
      averaged.three_cumulant,
      SpinBlocks(raw.three_cumulant.begin(), raw.three_cumulant.begin() + 2));
  EXPECT_TRUE(
      densities({"20"}, Eigen::VectorXd::Ones(1), true).two_cumulant.empty());
}

TEST(ReferenceRdmsTest, ThreadCountDoesNotChangeDensities) {
#ifndef _OPENMP
  GTEST_SKIP() << "OpenMP is disabled";
#else
  // Every determinant of CAS(8,8), large enough that the Gram, spin-average
  // and cumulant loops run threaded.
  constexpr std::size_t orbitals = 8;
  std::vector<std::string> determinants;
  for (unsigned alpha = 0; alpha < 1u << orbitals; ++alpha)
    for (unsigned beta = 0; beta < 1u << orbitals; ++beta) {
      if (std::popcount(alpha) != 4 || std::popcount(beta) != 4) continue;
      std::string occupations;
      for (std::size_t p = 0; p < orbitals; ++p)
        occupations.push_back("0ud2"[(alpha >> p & 1) + 2 * (beta >> p & 1)]);
      determinants.push_back(occupations);
    }
  Eigen::VectorXd coefficients(determinants.size());
  for (Eigen::Index k = 0; k < coefficients.size(); ++k)
    coefficients[k] = std::cos(0.37 * k + 0.1) / (1.0 + 0.01 * k);
  coefficients.normalize();
  const auto state = make_state(determinants, coefficients, orbitals);
  const int threads = omp_get_max_threads();
  for (const bool spin_average : {false, true}) {
    omp_set_num_threads(1);
    const auto serial = prepare_reference_rdms(*state, spin_average);
    omp_set_num_threads(4);
    const auto parallel = prepare_reference_rdms(*state, spin_average);
    omp_set_num_threads(threads);
    EXPECT_EQ(serial.one, parallel.one);
    EXPECT_EQ(serial.two, parallel.two);
    EXPECT_EQ(serial.two_cumulant, parallel.two_cumulant);
    EXPECT_EQ(serial.three_cumulant, parallel.three_cumulant);
  }
#endif
}

TEST(ReferenceRdmsTest, RemapsAndBuildsOneRdmBeyond64Orbitals) {
  constexpr std::size_t orbitals = 70;
  // Two-determinant correlated state spanning both 64-bit words: folded core at
  // MO 0, correlated orbitals at MO 1 and MO 65, and embedded core at MO 64.
  std::vector<std::size_t> active(orbitals), target(orbitals - 1);
  std::iota(active.begin(), active.end(), std::size_t{0});
  active.erase(active.begin() + 64);
  std::iota(target.begin(), target.end(), std::size_t{1});

  std::string d0(active.size(), '0'), d1(active.size(), '0');
  d0[0] = d1[0] = '2';  // MO 0 (folded core)
  d0[1] = 'u';          // MO 1
  d0[64] = 'd';         // MO 65
  d1[1] = '2';          // MO 1
  Eigen::Vector2d coeffs(0.8, 0.6);
  auto state = make_state({d0, d1}, coeffs, active.size());

  const auto mapped = rdm_ns::remap_reference(*state, active, target, {64});
  EXPECT_EQ(mapped.orbitals, orbitals - 1);
  EXPECT_EQ(mapped.folded_core, std::vector<std::size_t>{0});
  EXPECT_DOUBLE_EQ(mapped.coefficients[0], -0.8);
  EXPECT_DOUBLE_EQ(mapped.coefficients[1], 0.6);

  const auto one = rdm_ns::reference_one_rdm(mapped);
  const std::size_t m = mapped.orbitals;
  EXPECT_NEAR(one[0][0 * m + 0], 1.0, 1e-15);
  EXPECT_NEAR(one[1][0 * m + 0], 0.36, 1e-15);
  EXPECT_NEAR(one[0][63 * m + 63], 1.0, 1e-15);
  EXPECT_NEAR(one[1][63 * m + 63], 1.0, 1e-15);
  EXPECT_NEAR(one[1][64 * m + 64], 0.64, 1e-15);
  EXPECT_NEAR(one[1][0 * m + 64], 0.48, 1e-15);
  EXPECT_NEAR(one[1][64 * m + 0], 0.48, 1e-15);
}

TEST(ReferenceRdmsTest, SparseExpansionMatchesDirectTraces) {
  constexpr std::size_t orbitals = 16;
  std::vector<std::string> dets;
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = i + 1; j < 6; ++j) {
      std::string s(orbitals, '0');
      s[i] = '2';
      s[j] = '2';
      s[6 + i] = 'u';
      s[10 + (j % 6)] = 'd';
      dets.push_back(std::move(s));
    }
  Eigen::VectorXd coeffs(static_cast<Eigen::Index>(dets.size()));
  for (Eigen::Index k = 0; k < coeffs.size(); ++k)
    coeffs[k] = std::sin(0.3 * static_cast<double>(k + 1));
  coeffs.normalize();
  auto state = make_state(dets, coeffs, orbitals);
  std::vector<std::size_t> modes(orbitals);
  std::iota(modes.begin(), modes.end(), std::size_t{0});
  const auto mapped = rdm_ns::remap_reference(*state, modes, modes, {});
  const auto rdms =
      rdm_ns::prepare_reference_rdms(mapped, false, /*include_l3=*/false);
  double tr_a = 0.0, tr_b = 0.0;
  for (std::size_t p = 0; p < orbitals; ++p) {
    tr_a += rdms.one[0][p * orbitals + p];
    tr_b += rdms.one[1][p * orbitals + p];
  }
  EXPECT_NEAR(tr_a, 3.0, 1e-12);
  EXPECT_NEAR(tr_b, 3.0, 1e-12);
  double tr_aa = 0.0, tr_ab = 0.0, tr_bb = 0.0;
  for (std::size_t p = 0; p < orbitals; ++p)
    for (std::size_t q = 0; q < orbitals; ++q) {
      const std::size_t idx =
          ((p * orbitals + q) * orbitals + p) * orbitals + q;
      tr_aa += rdms.two[0][idx];
      tr_ab += rdms.two[1][idx];
      tr_bb += rdms.two[2][idx];
    }
  EXPECT_NEAR(tr_aa, 6.0, 1e-12);
  EXPECT_NEAR(tr_ab, 9.0, 1e-12);
  EXPECT_NEAR(tr_bb, 6.0, 1e-12);
}

TEST(ReferenceRdmsTest, RejectsUnsupportedReferenceStates) {
  Eigen::VectorXd unnormalized_coefficients = Eigen::VectorXd::Ones(2);
  auto unnormalized = make_state({"220", "202"}, unnormalized_coefficients, 3);
  EXPECT_THROW(prepare_reference_rdms(*unnormalized), std::invalid_argument);

  Eigen::VectorXcd complex_coefficients(1);
  complex_coefficients << std::complex<double>(1.0, 0.0);
  const std::vector<Configuration> one_determinant = {
      Configuration::from_spin_half_string("200")};
  StateVectorContainer complex_state(complex_coefficients, one_determinant,
                                     testing::create_test_orbitals(3, 3));
  EXPECT_THROW(prepare_reference_rdms(complex_state), std::invalid_argument);

  Eigen::VectorXd fixed_sector_coefficients(2);
  fixed_sector_coefficients << 1.0 / std::sqrt(2.0), 1.0 / std::sqrt(2.0);
  auto mixed_sector = make_state({"200", "u00"}, fixed_sector_coefficients, 3);
  EXPECT_THROW(prepare_reference_rdms(*mixed_sector), std::invalid_argument);

  StateVectorContainer spinless(
      Configuration::from_bitstring("110"),
      std::make_shared<qdk::chemistry::data::ModelOrbitals>(3));
  EXPECT_THROW(prepare_reference_rdms(spinless), std::invalid_argument);

  auto singly_occupied = make_state({"2u0"}, Eigen::VectorXd::Ones(1), 3);
  EXPECT_THROW(rdm_ns::remap_reference(*singly_occupied, {0, 1, 2}, {0}, {}),
               std::invalid_argument);
  auto correlated = make_state({"200", "020"}, Eigen::Vector2d(0.8, 0.6), 3);
  EXPECT_THROW(rdm_ns::remap_reference(*correlated, {0, 1, 2}, {0, 2}, {}),
               std::invalid_argument);
}

}  // namespace
