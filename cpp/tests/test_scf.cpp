// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>
#include <qdk/chemistry/scf/scf/scf_solver.h>
#include <qdk/chemistry/scf/util/gauxc_registry.h>
#include <qdk/chemistry/scf/util/int1e.h>
#include <spdlog/sinks/ostream_sink.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <qdk/chemistry/algorithms/hamiltonian.hpp>
#include <qdk/chemistry/algorithms/scf.hpp>
#include <qdk/chemistry/algorithms/stability.hpp>
#include <qdk/chemistry/constants.hpp>
#include <qdk/chemistry/data/ansatz.hpp>
#include <qdk/chemistry/data/basis_set.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <qdk/chemistry/utils/orbital_rotation.hpp>
#include <sstream>

#include "../src/qdk/chemistry/algorithms/microsoft/utils.hpp"
#include "qdk/chemistry/algorithms/microsoft/scf.hpp"
#include "qdk/chemistry/algorithms/microsoft/scf/src/scf/ks_impl.h"
#include "qdk/chemistry/algorithms/microsoft/scf/src/scf/scf_impl.h"
#include "qdk/chemistry/algorithms/microsoft/scf/src/scf_algorithm/asahf.h"
#include "ut_common.hpp"

using namespace qdk::chemistry::data;
using namespace qdk::chemistry::algorithms;

class ScfTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Clean up any test files from previous runs
    std::filesystem::remove("temp.orbitals.xyz");
  }

  void TearDown() override {
    // Clean up test files
    std::filesystem::remove("temp.orbitals.xyz");
  }
};

class TestSCF : public ScfSolver {
 public:
  std::string name() const override { return "test_scf"; }

 protected:
  std::pair<double, std::shared_ptr<Wavefunction>> _run_impl(
      std::shared_ptr<Structure> /*structure*/, int charge, int multiplicity,
      std::variant<std::shared_ptr<Orbitals>, std::shared_ptr<BasisSet>,
                   std::string>
      /*basis_or_guess*/
  ) const override {
    // Dummy implementation for testing
    Eigen::MatrixXd coefficients = Eigen::MatrixXd::Zero(3, 3);
    Eigen::VectorXd energies = Eigen::VectorXd::Zero(3);

    auto orbitals = std::make_shared<Orbitals>(coefficients, energies,
                                               std::nullopt, nullptr);
    auto wfn =
        std::make_shared<Wavefunction>(std::make_unique<StateVectorContainer>(
            Configuration::from_spin_half_string("000"), orbitals));
    return {0.0, wfn};
  }
};

class MissingCanonicalAliasSCF : public TestSCF {
 public:
  std::string name() const override { return "missing_canonical_alias_scf"; }

  std::vector<std::string> aliases() const override { return {"other_name"}; }
};

class OrthogonalizationSCF : public qdk::chemistry::scf::SCFImpl {
 public:
  using SCFImpl::compute_orthogonalization_matrix_;
  using SCFImpl::SCFImpl;
};

TEST_F(ScfTest, OverlapOrthogonalizationDiscardsRoundoffAndZeroEigenvalues) {
  namespace qcs = qdk::chemistry::scf;
  auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
      *testing::create_water_structure(), 0, 1);
  qcs::SCFConfig config{};
  config.basis = "sto-3g";
  for (double threshold : {-1.0, 0.0, 1e-6}) {
    config.lindep_threshold = threshold;
    OrthogonalizationSCF solver(molecule, config, true);
    for (double smallest : {-1e-16, 0.0}) {
      qcs::RowMajorMatrix overlap = qcs::RowMajorMatrix::Identity(7, 7);
      overlap(0, 0) = smallest;
      qcs::RowMajorMatrix transform;
      ASSERT_NO_THROW(
          solver.compute_orthogonalization_matrix_(overlap, &transform));
      ASSERT_EQ(transform.cols(), 6);
      EXPECT_TRUE(transform.allFinite());
      EXPECT_TRUE((transform.transpose() * overlap * transform)
                      .isApprox(qcs::RowMajorMatrix::Identity(6, 6), 1e-12));
    }
  }
}

TEST_F(ScfTest, OverlapOrthogonalizationRejectsIndefiniteOverlap) {
  namespace qcs = qdk::chemistry::scf;
  auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
      *testing::create_water_structure(), 0, 1);
  qcs::SCFConfig config{};
  config.basis = "sto-3g";
  OrthogonalizationSCF solver(molecule, config, true);
  qcs::RowMajorMatrix overlap = qcs::RowMajorMatrix::Identity(7, 7);
  overlap(0, 0) = -1e-4;
  qcs::RowMajorMatrix transform;
  EXPECT_THROW(solver.compute_orthogonalization_matrix_(overlap, &transform),
               std::runtime_error);
}

TEST_F(ScfTest, Factory) {
  auto available_solvers = ScfSolverFactory::available();
  EXPECT_NE(
      std::find(available_solvers.begin(), available_solvers.end(), "qdk"),
      available_solvers.end());
  EXPECT_NE(std::find(available_solvers.begin(), available_solvers.end(),
                      "qdk_stabilized"),
            available_solvers.end());
  EXPECT_EQ(std::find(available_solvers.begin(), available_solvers.end(),
                      "stabilized"),
            available_solvers.end());
  EXPECT_EQ(std::find(available_solvers.begin(), available_solvers.end(),
                      "stabilized_scf"),
            available_solvers.end());
  EXPECT_EQ(ScfSolverFactory::create("stabilized")->name(), "qdk_stabilized");
  EXPECT_EQ(ScfSolverFactory::create("stabilized_scf")->name(),
            "qdk_stabilized");
  EXPECT_THROW(ScfSolverFactory::create("nonexistent_solver"),
               std::runtime_error);
  EXPECT_NO_THROW(ScfSolverFactory::register_instance(
      []() -> ScfSolverFactory::return_type {
        return std::make_unique<TestSCF>();
      }));
  EXPECT_THROW(ScfSolverFactory::register_instance(
                   []() -> ScfSolverFactory::return_type {
                     return std::make_unique<TestSCF>();
                   }),
               qdk::chemistry::DuplicateRegistrationError);
  EXPECT_THROW(ScfSolverFactory::register_instance(
                   []() -> ScfSolverFactory::return_type {
                     return std::make_unique<MissingCanonicalAliasSCF>();
                   }),
               std::invalid_argument);
  auto test_scf = ScfSolverFactory::create("test_scf");
}

TEST_F(ScfTest, StabilizedScfSolverPassthrough) {
  auto water = testing::create_water_structure();
  auto regular_scf_solver = ScfSolverFactory::create("qdk");
  regular_scf_solver->settings().set("method", "hf");
  auto [regular_energy, regular_wavefunction] =
      regular_scf_solver->run(water, 0, 1, "sto-3g");

  auto scf_solver = ScfSolverFactory::create("qdk_stabilized");
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("max_stability_iterations", 0);

  auto [energy, wavefunction] = scf_solver->run(water, 0, 1, "sto-3g");

  EXPECT_NEAR(energy, regular_energy, testing::scf_energy_tolerance);
  EXPECT_TRUE(regular_wavefunction->get_orbitals()->is_restricted());
  EXPECT_TRUE(wavefunction->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, StabilizedScfSolverPrefersExternalInstability) {
  auto n2 = testing::create_stretched_n2_structure(1.6);

  auto regular_scf_solver = ScfSolverFactory::create("qdk");
  regular_scf_solver->settings().set("method", "hf");
  auto [_regular_energy, regular_wavefunction] =
      regular_scf_solver->run(n2, 0, 1, "def2-svp");

  auto stability_checker = StabilityCheckerFactory::create("qdk");
  stability_checker->settings().set("internal", true);
  stability_checker->settings().set("external", true);
  auto [regular_is_stable, regular_stability_result] =
      stability_checker->run(regular_wavefunction);

  EXPECT_FALSE(regular_stability_result->is_internal_stable());
  EXPECT_FALSE(regular_stability_result->is_external_stable());
  EXPECT_FALSE(regular_is_stable);

  auto stabilized_scf_solver = ScfSolverFactory::create("qdk_stabilized");
  stabilized_scf_solver->settings().set("method", "hf");
  stabilized_scf_solver->settings().set("max_stability_iterations", 1);
  stabilized_scf_solver->settings().set("fail_on_unstable", false);
  auto [stabilized_energy, stabilized_wavefunction] =
      stabilized_scf_solver->run(n2, 0, 1, "def2-svp");

  EXPECT_LT(stabilized_energy, _regular_energy);
  EXPECT_FALSE(stabilized_wavefunction->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Water) {
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();
  // Default settings
  auto [E_default, wfn_default] = scf_solver->run(water, 0, 1, "def2-svp");
  auto orbitals_default = wfn_default->get_orbitals();
  EXPECT_NEAR(E_default, -75.9229032345009, testing::scf_energy_tolerance);
  EXPECT_TRUE(orbitals_default->is_restricted());

  // Change basis set to def2-tzvp
  scf_solver = ScfSolverFactory::create();
  std::cout << scf_solver->settings().to_json().dump(2) << std::endl;
  auto [E_def2tzvp, wfn_def2tzvp] = scf_solver->run(water, 0, 1, "def2-tzvp");
  EXPECT_NEAR(E_def2tzvp, -76.0205776517675, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, Lithium) {
  auto li = testing::create_li_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Default settings
  auto [E_default, wfn_default] = scf_solver->run(li, 0, 2, "def2-svp");
  EXPECT_NEAR(E_default, -7.4250663561, testing::scf_energy_tolerance);
  EXPECT_FALSE(wfn_default->get_orbitals()->is_restricted());

  // Li +1 should be a singlet
  auto [E_li_plus_1, wfn_li_plus_1] = scf_solver->run(li, 1, 1, "def2-svp");
  EXPECT_NEAR(E_li_plus_1, -7.2328981138900552, testing::scf_energy_tolerance);
  EXPECT_TRUE(wfn_li_plus_1->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Oxygen) {
  auto o2 = testing::create_o2_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Default should be a singlet
  auto [E_singlet, wfn_singlet] = scf_solver->run(o2, 0, 1, "sto-3g");

  // Run as a triplet
  auto [E_triplet, wfn_triplet] = scf_solver->run(o2, 0, 3, "sto-3g");

  EXPECT_NEAR(E_singlet, -147.551127403083, testing::scf_energy_tolerance);
  EXPECT_NEAR(E_triplet, -147.633969643351, testing::scf_energy_tolerance);

  // Check singlet orbitals
  EXPECT_TRUE(wfn_singlet->get_orbitals()->is_restricted());

  // Check triplet orbitals
  EXPECT_FALSE(wfn_triplet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, OH_ROHF_DIIS) {
  auto oh = testing::create_oh_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("enable_gdm", false);
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("scf_type", "restricted");
  auto [E_doublet, wfn_doublet] = scf_solver->run(oh, 0, 2, "sto-3g");

  EXPECT_NEAR(E_doublet, -74.361530753176, testing::scf_energy_tolerance);

  // Check doublet orbitals
  EXPECT_TRUE(wfn_doublet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, OH_ROHF_INCORE_DIIS) {
  auto oh = testing::create_oh_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("enable_gdm", false);
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("scf_type", "restricted");
  scf_solver->settings().set("eri_method", "incore");
  auto [E_doublet, wfn_doublet] = scf_solver->run(oh, 0, 2, "sto-3g");

  EXPECT_NEAR(E_doublet, -74.361530753176, testing::scf_energy_tolerance);

  // Check doublet orbitals
  EXPECT_TRUE(wfn_doublet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, OH_ROKS_invalid) {
  auto oh = testing::create_oh_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("scf_type", "restricted");

  // Restricted ROKS should reject this open-shell doublet case.
  EXPECT_THROW(scf_solver->run(oh, 0, 2, "sto-3g"), std::invalid_argument);
}

TEST_F(ScfTest, Oxygen_atom_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  // Default should be a singlet
  auto [E_singlet, wfn_singlet] = scf_solver->run(oxygen, 0, 1, "cc-pvdz");
  EXPECT_NEAR(E_singlet, -74.873106298, testing::scf_energy_tolerance);
  // Check singlet orbitals
  EXPECT_TRUE(wfn_singlet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Oxygen_atom_history_size_limit_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("gdm_bfgs_history_size_limit", 20);
  // Default should be a singlet
  auto [E_singlet, wfn_singlet] = scf_solver->run(oxygen, 0, 1, "cc-pvdz");
  EXPECT_NEAR(E_singlet, -74.873106298, testing::scf_energy_tolerance);
  // Check singlet orbitals
  EXPECT_TRUE(wfn_singlet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Oxygen_atom_one_diis_step_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("gdm_max_diis_iteration", 1);

  auto [E_singlet, wfn_singlet] = scf_solver->run(oxygen, 0, 1, "cc-pvdz");
  EXPECT_NEAR(E_singlet, -74.873106298, testing::scf_energy_tolerance);
  // Check singlet orbitals
  EXPECT_TRUE(wfn_singlet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Water_triplet_gdm) {
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();
  // Default settings
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  auto [E_default, wfn_default] = scf_solver->run(water, 0, 3, "def2-svp");
  auto orbitals_default = wfn_default->get_orbitals();
  EXPECT_NEAR(E_default, -76.0343083322644, testing::scf_energy_tolerance);
  EXPECT_FALSE(orbitals_default->is_restricted());
}

TEST_F(ScfTest, Oxygen_atom_charged_doublet_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("max_iterations", 100);

  auto [E_doublet, wfn_doublet] = scf_solver->run(oxygen, 1, 2, "cc-pvdz");
  EXPECT_NEAR(E_doublet, -74.416994299, testing::scf_energy_tolerance);
  // Check singlet orbitals
  EXPECT_FALSE(wfn_doublet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, OH_ROHF_GDM) {
  auto oh = testing::create_oh_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("scf_type", "restricted");
  auto [E_doublet, wfn_doublet] = scf_solver->run(oh, 0, 2, "sto-3g");

  EXPECT_NEAR(E_doublet, -74.361530753176, testing::scf_energy_tolerance);

  // Check doublet orbitals
  EXPECT_TRUE(wfn_doublet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, X2CSettings) {
  auto solver = ScfSolverFactory::create("qdk");
  EXPECT_EQ(solver->settings().get<std::string>("relativity"), "");
  EXPECT_NO_THROW(solver->settings().set("relativity", "sf-x2c"));
  EXPECT_NO_THROW(solver->settings().set("relativity", "sf-x2c-contracted"));
  EXPECT_THROW(solver->settings().set("relativity", "unsupported"),
               std::invalid_argument);
}

TEST_F(ScfTest, X2CWaterRHFReferences) {
  auto water = testing::create_water_structure();
  const std::vector<std::pair<std::string, double>> references = {
      {"sf-x2c", -74.98146893703478},
      {"sf-x2c-contracted", -74.98498098619933}};

  for (const auto& [relativity, reference_energy] : references) {
    SCOPED_TRACE(relativity);
    auto solver = ScfSolverFactory::create("qdk");
    solver->settings().set("relativity", relativity);
    solver->settings().set("enable_gdm", false);
    solver->settings().set("scf_type", "restricted");
    solver->settings().set("convergence_threshold", 1e-10);
    auto [energy, wavefunction] = solver->run(water, 0, 1, "sto-3g");

    EXPECT_NEAR(energy, reference_energy, testing::scf_energy_tolerance);
    EXPECT_TRUE(wavefunction->get_orbitals()->is_restricted());

    auto constructor = HamiltonianConstructorFactory::create("qdk");
    constructor->settings().set("relativity", relativity);
    auto hamiltonian = constructor->run(wavefunction->get_orbitals());
    Ansatz mean_field_ansatz(hamiltonian, wavefunction);
    EXPECT_NEAR(mean_field_ansatz.calculate_energy(), energy,
                testing::scf_energy_tolerance);
  }
}

TEST_F(ScfTest, X2COxygenUHFReference) {
  auto solver = ScfSolverFactory::create("qdk");
  solver->settings().set("relativity", "sf-x2c");
  solver->settings().set("enable_gdm", false);
  solver->settings().set("scf_type", "unrestricted");
  solver->settings().set("convergence_threshold", 1e-10);
  auto [energy, wavefunction] =
      solver->run(testing::create_o2_structure(), 0, 3, "sto-3g");

  EXPECT_NEAR(energy, -147.7128649561073, testing::scf_energy_tolerance);
  EXPECT_FALSE(wavefunction->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, X2COHROHFReference) {
  auto solver = ScfSolverFactory::create("qdk");
  solver->settings().set("relativity", "sf-x2c");
  solver->settings().set("enable_gdm", false);
  solver->settings().set("scf_type", "restricted");
  solver->settings().set("convergence_threshold", 1e-10);
  auto [energy, wavefunction] =
      solver->run(testing::create_oh_structure(), 0, 2, "sto-3g");

  EXPECT_NEAR(energy, -74.40108455493879, testing::scf_energy_tolerance);
  EXPECT_TRUE(wavefunction->get_orbitals()->is_restricted());
}

namespace {
struct LoggerGuard {
  std::shared_ptr<spdlog::logger> logger;
  std::vector<spdlog::sink_ptr> sinks;
  qdk::chemistry::utils::LogLevel level;
  ~LoggerGuard() {
    logger->sinks() = std::move(sinks);
    qdk::chemistry::utils::Logger::set_global_level(level);
  }
};

void expect_x2c_gdm_matches_diis(std::shared_ptr<Structure> structure,
                                 int multiplicity) {
  using qdk::chemistry::utils::Logger;
  using qdk::chemistry::utils::LogLevel;
  std::ostringstream messages;
  auto logger = Logger::get();
  LoggerGuard guard{logger, logger->sinks(), Logger::get_global_level()};
  logger->sinks().push_back(
      std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
  Logger::set_global_level(LogLevel::info);

  for (const std::string relativity : {"sf-x2c", "sf-x2c-contracted"}) {
    SCOPED_TRACE(relativity);
    double diis_energy = 0.0;
    for (const bool gdm : {false, true}) {
      auto solver = ScfSolverFactory::create("qdk");
      solver->settings().set("relativity", relativity);
      solver->settings().set("scf_type", "restricted");
      solver->settings().set("enable_gdm", gdm);
      solver->settings().set("convergence_threshold", gdm ? 1e-7 : 1e-10);
      solver->settings().set("gdm_max_diis_iteration", 2);
      solver->settings().set("energy_thresh_diis_switch", 1e-14);
      messages.str("");
      auto [energy, wavefunction] =
          solver->run(structure, 0, multiplicity, "sto-3g");
      EXPECT_TRUE(wavefunction->get_orbitals()->is_restricted());
      if (gdm) {
        EXPECT_NE(messages.str().find("Switching from DIIS to GDM"),
                  std::string::npos);
        EXPECT_NEAR(energy, diis_energy, testing::scf_energy_tolerance);
      } else {
        diis_energy = energy;
      }
    }
  }
}

void expect_rohf_gdm_empty_subspace(std::shared_ptr<Structure> structure,
                                    int multiplicity, const std::string& basis,
                                    const std::array<size_t, 3>& orbital_counts,
                                    double reference_energy) {
  using qdk::chemistry::utils::Logger;
  using qdk::chemistry::utils::LogLevel;
  std::ostringstream messages;
  auto logger = Logger::get();
  LoggerGuard guard{logger, logger->sinks(), Logger::get_global_level()};
  logger->sinks().push_back(
      std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
  Logger::set_global_level(LogLevel::info);

  auto solver = ScfSolverFactory::create("qdk");
  solver->settings().set("method", "hf");
  solver->settings().set("scf_type", "restricted");
  solver->settings().set("eri_method", "incore");
  solver->settings().set("enable_gdm", true);
  solver->settings().set("gdm_max_diis_iteration", 2);
  solver->settings().set("convergence_threshold", 1e-9);
  auto [energy, wavefunction] = solver->run(structure, 0, multiplicity, basis);
  const auto orbitals = wavefunction->get_orbitals();
  const auto [n_alpha, n_beta] = wavefunction->get_total_num_electrons();
  const auto n_mo = orbitals->get_num_molecular_orbitals();

  EXPECT_NE(messages.str().find("Switching from DIIS to GDM"),
            std::string::npos);
  EXPECT_TRUE(orbitals->is_restricted());
  EXPECT_EQ(n_beta, orbital_counts[0]);
  EXPECT_EQ(n_alpha - n_beta, orbital_counts[1]);
  EXPECT_EQ(n_mo - n_alpha, orbital_counts[2]);
  EXPECT_TRUE(std::isfinite(energy));
  // Independent PySCF ROHF references at the same geometries and spin.
  EXPECT_NEAR(energy, reference_energy, testing::scf_energy_tolerance);

  const auto& coefficients =
      orbitals->coefficients()->block({axes::alpha(), axes::alpha()});
  EXPECT_TRUE(coefficients.allFinite());
  EXPECT_TRUE(
      (coefficients.transpose() * orbitals->get_overlap_matrix() * coefficients)
          .isApprox(Eigen::MatrixXd::Identity(n_mo, n_mo), 1e-10));
}
}  // namespace

TEST_F(ScfTest, X2COHROHFGdmMatchesDiis) {
  expect_x2c_gdm_matches_diis(testing::create_oh_structure(), 2);
}

TEST_F(ScfTest, X2CWaterRHFGdmMatchesDiis) {
  expect_x2c_gdm_matches_diis(testing::create_water_structure(), 1);
}

TEST_F(ScfTest, H2TripletROHFGdmZeroClosed) {
  auto structure = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.4}},
      std::vector<std::string>{"H", "H"});
  expect_rohf_gdm_empty_subspace(structure, 3, "6-31g", {0, 2, 2},
                                 -0.7559669868614357);
}

TEST_F(ScfTest, HeHDoubletROHFGdmZeroVirtual) {
  auto structure = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.5}},
      std::vector<std::string>{"He", "H"});
  expect_rohf_gdm_empty_subspace(structure, 2, "sto-3g", {1, 1, 0},
                                 -3.0333242753488783);
}

TEST_F(ScfTest, X2CRejectsEcp) {
  auto solver = ScfSolverFactory::create("qdk");
  solver->settings().set("relativity", "sf-x2c");
  EXPECT_THROW(solver->run(testing::create_agh_structure(), 0, 1, "def2-svp"),
               std::invalid_argument);
}

TEST_F(ScfTest, X2CRejectsAnalyticNuclearGradient) {
  qdk::chemistry::algorithms::microsoft::ScfSolver gradient_solver;
  gradient_solver.settings().set("relativity", "sf-x2c");
  EXPECT_THROW(
      gradient_solver.run_with_analytic_gradient(
          testing::create_water_structure(), 0, 1, std::string("sto-3g")),
      std::invalid_argument);
}

TEST_F(ScfTest, GeometryChangingOrbitalRestartFollowsAtoms) {
  // A large common translation must not hide a small displacement.
  auto old_structure = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{1e8, 0, 0}, {1e8, 0, 1.4}},
      std::vector<std::string>{"H", "H"});
  auto current_structure = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{1e8, 0, 0}, {1e8, 0, 1.4001}},
      std::vector<std::string>{"H", "H"});
  auto center_error = [](const auto& wavefunction, const auto& structure) {
    return (wavefunction->get_orbitals()
                ->get_basis_set()
                ->get_structure()
                ->get_coordinates() -
            structure->get_coordinates())
        .cwiseAbs()
        .maxCoeff();
  };
  for (const std::string relativity : {"", "sf-x2c", "sf-x2c-contracted"}) {
    SCOPED_TRACE(relativity);
    auto solver = ScfSolverFactory::create("qdk");
    solver->settings().set("relativity", relativity);
    solver->settings().set("enable_gdm", false);
    solver->settings().set("convergence_threshold", 1e-10);
    auto [old_energy, old_wavefunction] =
        solver->run(old_structure, 0, 1, "sto-3g");
    auto [reference, fresh] = solver->run(current_structure, 0, 1, "sto-3g");
    auto [actual, restarted] =
        solver->run(current_structure, 0, 1, old_wavefunction->get_orbitals());
    EXPECT_NEAR(actual, reference, testing::scf_energy_tolerance);
    EXPECT_LT(center_error(restarted, current_structure),
              testing::numerical_zero_tolerance);
    EXPECT_LT(center_error(old_wavefunction, old_structure),
              testing::numerical_zero_tolerance);
  }
}

TEST_F(ScfTest, NormalizedBasisCoefficientScaleInvariant) {
  auto structure = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{0, 0, 0}, {0, 0, 1.4}},
      std::vector<std::string>{"H", "H"});
  for (const std::string relativity : {"", "sf-x2c", "sf-x2c-contracted"}) {
    SCOPED_TRACE(relativity);
    auto solver = ScfSolverFactory::create("qdk");
    solver->settings().set("relativity", relativity);
    solver->settings().set("enable_gdm", false);
    double reference_energy = 0;
    Eigen::MatrixXd reference_overlap;
    for (double scale : {1.0, 1e-7}) {
      auto basis = std::make_shared<BasisSet>(
          "scaled",
          std::vector<Shell>{Shell(0, OrbitalType::S, std::vector<double>{1},
                                   std::vector<double>{scale}),
                             Shell(1, OrbitalType::S, std::vector<double>{1},
                                   std::vector<double>{scale})},
          structure);
      auto [energy, wavefunction] = solver->run(structure, 0, 1, basis);
      const auto& overlap = wavefunction->get_orbitals()->get_overlap_matrix();
      if (scale == 1) {
        reference_energy = energy;
        reference_overlap = overlap;
      } else {
        EXPECT_NEAR(energy, reference_energy, testing::scf_energy_tolerance);
        EXPECT_LT((overlap - reference_overlap).norm(), 1e-12);
      }
      EXPECT_NEAR(overlap(0, 1), std::exp(-0.98), 1e-12);
    }
  }
}

TEST_F(ScfTest, X2CRejectsPolarizabilityBeforeBasisSetup) {
  namespace qcs = qdk::chemistry::scf;
  auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
      *testing::create_water_structure(), 0, 1);
  for (auto relativity :
       {qcs::Relativity::SFX2C, qcs::Relativity::SFX2CContracted}) {
    qcs::SCFConfig config{};
    config.relativity = relativity;
    config.require_polarizability = true;
    EXPECT_THROW(qcs::SCF::make_hf_solver(molecule, config),
                 std::invalid_argument);
  }
}

TEST_F(ScfTest, Oxygen_atom_ROHF_GDM) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("scf_type", "restricted");
  auto [E_triplet, wfn_triplet] = scf_solver->run(oxygen, 0, 3, "cc-pvdz");

  EXPECT_NEAR(E_triplet, -74.787513074624, testing::scf_energy_tolerance);

  // Check triplet orbitals are restricted (ROHF)
  EXPECT_TRUE(wfn_triplet->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, Oxygen_atom_invalid_energy_thresh_diis_switch_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("energy_thresh_diis_switch", -2e-4);

  EXPECT_THROW(scf_solver->run(oxygen, 0, 1, "cc-pvdz"), std::invalid_argument);
}

TEST_F(ScfTest, Oxygen_atom_invalid_bfgs_history_size_limit_gdm) {
  auto oxygen = testing::create_oxygen_structure();
  auto scf_solver = ScfSolverFactory::create();
  // cc-pvdz
  scf_solver->settings().set("method", "pbe");
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("gdm_bfgs_history_size_limit", 0);

  EXPECT_THROW(scf_solver->run(oxygen, 0, 1, "cc-pvdz"), std::invalid_argument);
}

TEST_F(ScfTest, WaterDftB3lyp) {
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set B3LYP DFT method
  scf_solver->settings().set("method", "b3lyp");

  auto [E_b3lyp, wfn_b3lyp] = scf_solver->run(water, 0, 1, "def2-svp");

  EXPECT_NEAR(E_b3lyp, -76.3334200741567, testing::scf_energy_tolerance);
  EXPECT_TRUE(wfn_b3lyp->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, WaterDftPbe) {
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set PBE DFT method
  scf_solver->settings().set("method", "pbe");

  auto [E_pbe, wfn_pbe] = scf_solver->run(water, 0, 1, "def2-svp");

  EXPECT_NEAR(E_pbe, -76.251126664739658, testing::scf_energy_tolerance);
  EXPECT_TRUE(wfn_pbe->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, WaterRangeSeparatedDftDirectMatchesIncore) {
  auto water = testing::create_water_structure();

  auto direct_solver = ScfSolverFactory::create();
  direct_solver->settings().set("method", "cam-b3lyp");
  direct_solver->settings().set("eri_method", "direct");
  auto [direct_energy, direct_wavefunction] =
      direct_solver->run(water, 0, 1, "sto-3g");

  auto incore_solver = ScfSolverFactory::create();
  incore_solver->settings().set("method", "cam-b3lyp");
  incore_solver->settings().set("eri_method", "incore");
  auto [incore_energy, incore_wavefunction] =
      incore_solver->run(water, 0, 1, "sto-3g");

  EXPECT_TRUE(std::isfinite(direct_energy));
  EXPECT_TRUE(std::isfinite(incore_energy));
  EXPECT_TRUE(direct_wavefunction->get_orbitals()->is_restricted());
  EXPECT_TRUE(incore_wavefunction->get_orbitals()->is_restricted());
  EXPECT_NEAR(direct_energy, incore_energy,
              2.0 * testing::scf_energy_tolerance);
}

TEST_F(ScfTest, WaterRangeSeparatedDftDirectEnergy) {
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "cam-b3lyp");
  scf_solver->settings().set("eri_method", "direct");

  auto [energy, wavefunction] = scf_solver->run(water, 0, 1, "sto-3g");

  EXPECT_NEAR(energy, -75.27665598860905, testing::scf_energy_tolerance);
  EXPECT_TRUE(wavefunction->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, LithiumRangeSeparatedDftDirectEnergyUks) {
  auto lithium = testing::create_li_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "cam-b3lyp");
  scf_solver->settings().set("eri_method", "direct");

  auto [energy, wavefunction] = scf_solver->run(lithium, 0, 2, "sto-3g");

  EXPECT_NEAR(energy, -7.349944245422233, testing::scf_energy_tolerance);
  EXPECT_FALSE(wavefunction->get_orbitals()->is_restricted());
}

TEST_F(ScfTest, LithiumDftB3lypUks) {
  auto lithium = testing::create_li_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set B3LYP DFT method with UKS for lithium
  scf_solver->settings().set("method", "b3lyp");

  // Lithium should naturally be UKS due to its doublet ground state
  auto [energy_b3lyp, wfn_b3lyp] = scf_solver->run(lithium, 0, 2, "def2-svp");
  auto orbitals_b3lyp = wfn_b3lyp->get_orbitals();

  // Check that we get the expected energy
  EXPECT_NEAR(energy_b3lyp, -7.484980651804635, testing::scf_energy_tolerance);
  EXPECT_FALSE(
      orbitals_b3lyp->is_restricted());  // Should be UKS (unrestricted)

  // Check that basis set is populated
  EXPECT_TRUE(orbitals_b3lyp->has_basis_set());
  EXPECT_TRUE(orbitals_b3lyp->has_overlap_matrix());

  // Check occupations - lithium should have 2 alpha electrons and 1 beta
  // electron
  auto [occupations_alpha, occupations_beta] =
      wfn_b3lyp->get_total_orbital_occupations();
  double total_alpha_electrons = occupations_alpha.sum();
  double total_beta_electrons = occupations_beta.sum();
  EXPECT_NEAR(total_alpha_electrons, 2.0, testing::numerical_zero_tolerance);
  EXPECT_NEAR(total_beta_electrons, 1.0, testing::numerical_zero_tolerance);
}

TEST_F(ScfTest, LithiumDftPbeUks) {
  auto lithium = testing::create_li_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set PBE DFT method with UKS for lithium
  scf_solver->settings().set("method", "pbe");

  auto [energy_pbe, wfn_pbe] = scf_solver->run(lithium, 0, 2, "def2-svp");
  auto orbitals_pbe = wfn_pbe->get_orbitals();

  // Check that we get reasonable DFT results (don't check specific energy for
  // PBE)
  EXPECT_FALSE(orbitals_pbe->is_restricted());  // Should be UKS (unrestricted)

  // Check that basis set is populated
  EXPECT_TRUE(orbitals_pbe->has_basis_set());
  EXPECT_TRUE(orbitals_pbe->has_overlap_matrix());

  // Check occupations
  auto [occupations_alpha, occupations_beta] =
      wfn_pbe->get_total_orbital_occupations();
  double total_alpha_electrons = occupations_alpha.sum();
  double total_beta_electrons = occupations_beta.sum();
  EXPECT_NEAR(total_alpha_electrons, 2.0, testing::numerical_zero_tolerance);
  EXPECT_NEAR(total_beta_electrons, 1.0, testing::numerical_zero_tolerance);

  // Check energy
  EXPECT_NEAR(energy_pbe, -7.4539012980211972, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, OxygenTripletDftB3lypUks) {
  auto oxygen_molecule = testing::create_o2_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set B3LYP DFT method for O2 triplet state
  scf_solver->settings().set("method", "b3lyp");

  auto [energy_b3lyp, wfn_b3lyp] =
      scf_solver->run(oxygen_molecule, 0, 3, "def2-svp");
  auto orbitals_b3lyp = wfn_b3lyp->get_orbitals();

  // Check that we get the expected energy
  EXPECT_NEAR(energy_b3lyp, -150.20469858420449, testing::scf_energy_tolerance);
  EXPECT_FALSE(
      orbitals_b3lyp->is_restricted());  // Should be UKS (unrestricted)

  // Check that basis set is populated
  EXPECT_TRUE(orbitals_b3lyp->has_basis_set());
  EXPECT_TRUE(orbitals_b3lyp->has_overlap_matrix());

  // Check occupations - O2 triplet should have 9 alpha and 7 beta electrons
  auto [occupations_alpha, occupations_beta] =
      wfn_b3lyp->get_total_orbital_occupations();
  double total_alpha_electrons = occupations_alpha.sum();
  double total_beta_electrons = occupations_beta.sum();
  EXPECT_NEAR(total_alpha_electrons, 9.0, testing::numerical_zero_tolerance);
  EXPECT_NEAR(total_beta_electrons, 7.0, testing::numerical_zero_tolerance);
}

TEST_F(ScfTest, OxygenTripletDftPbeUks) {
  auto oxygen_molecule = testing::create_o2_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set PBE DFT method for O2 triplet state
  scf_solver->settings().set("method", "pbe");

  auto [energy_pbe, wfn_pbe] =
      scf_solver->run(oxygen_molecule, 0, 3, "def2-svp");
  auto orbitals_pbe = wfn_pbe->get_orbitals();

  // Check that we get reasonable DFT results (don't check specific energy for
  // PBE)
  EXPECT_FALSE(orbitals_pbe->is_restricted());  // Should be UKS (unrestricted)

  // Check that basis set is populated
  EXPECT_TRUE(orbitals_pbe->has_basis_set());
  EXPECT_TRUE(orbitals_pbe->has_overlap_matrix());

  // Check occupations - O2 triplet should have 9 alpha and 7 beta electrons
  auto [occupations_alpha, occupations_beta] =
      wfn_pbe->get_total_orbital_occupations();
  double total_alpha_electrons = occupations_alpha.sum();
  double total_beta_electrons = occupations_beta.sum();
  EXPECT_NEAR(total_alpha_electrons, 9.0, testing::numerical_zero_tolerance);
  EXPECT_NEAR(total_beta_electrons, 7.0, testing::numerical_zero_tolerance);

  // Check energy
  EXPECT_NEAR(energy_pbe, -150.06573508243739, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, DftMethodCaseInsensitive) {
  auto water = testing::create_water_structure();

  // Test uppercase
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "B3LYP");
  auto [energy_upper, wfn_upper] = scf_solver->run(water, 0, 1, "sto-3g");
  auto orbitals_upper = wfn_upper->get_orbitals();

  // Test lowercase
  scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "b3lyp");
  auto [energy_lower, wfn_lower] = scf_solver->run(water, 0, 1, "sto-3g");
  auto orbitals_lower = wfn_lower->get_orbitals();

  // Should give the same result
  EXPECT_NEAR(energy_upper, energy_lower, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, Settings_EdgeCases) {
  auto water = testing::create_water_structure();

  // Test invalid method - should throw during solve
  EXPECT_THROW(
      {
        auto scf_solver = ScfSolverFactory::create();
        scf_solver->settings().set("method", "not_a_method");
        scf_solver->run(water, 0, 1, "def2-svp");
      },
      std::runtime_error);

  // Test invalid basis set - should throw during solve
  EXPECT_THROW(
      {
        auto scf_solver = ScfSolverFactory::create();
        scf_solver->run(water, 0, 1, "not_a_basis");
      },
      std::invalid_argument);

  // Test setting non-existent setting - should throw
  EXPECT_THROW(
      {
        auto scf_solver = ScfSolverFactory::create();
        scf_solver->settings().set("not_a_real_setting", 123);
      },
      std::runtime_error);

  // Test invalid max_iterations - should throw during solve
  EXPECT_THROW(
      {
        auto scf_solver = ScfSolverFactory::create();
        scf_solver->settings().set("max_iterations", "not_a_number");
        scf_solver->run(water, 0, 1, "def2-svp");
      },
      qdk::chemistry::data::SettingTypeMismatch);
}

TEST_F(ScfTest, EriMethodSetting) {
  auto water = testing::create_water_structure();

  // Test default eri_method (direct)
  auto scf_solver_direct = ScfSolverFactory::create();
  EXPECT_EQ(scf_solver_direct->settings().get<std::string>("eri_method"),
            "direct");
  auto [energy_direct, wfn_direct] =
      scf_solver_direct->run(water, 0, 1, "sto-3g");

  // Test eri_method = incore
  auto scf_solver_incore = ScfSolverFactory::create();
  scf_solver_incore->settings().set("eri_method", "incore");
  EXPECT_EQ(scf_solver_incore->settings().get<std::string>("eri_method"),
            "incore");
  auto [energy_incore, wfn_incore] =
      scf_solver_incore->run(water, 0, 1, "sto-3g");

  // Both methods should give the same energy
  EXPECT_NEAR(energy_direct, energy_incore, testing::scf_energy_tolerance);

  // Test invalid eri_method - should throw when setting invalid value
  EXPECT_THROW(
      {
        auto scf_solver = ScfSolverFactory::create();
        scf_solver->settings().set("eri_method", "not_a_method");
      },
      std::invalid_argument);

  // Test default shell_pair_threshold
  auto scf_solver_spt = ScfSolverFactory::create();
  EXPECT_DOUBLE_EQ(
      scf_solver_spt->settings().get<double>("shell_pair_threshold"), 1e-12);

  // Test setting shell_pair_threshold and running
  scf_solver_spt->settings().set("shell_pair_threshold", 1e-10);
  EXPECT_DOUBLE_EQ(
      scf_solver_spt->settings().get<double>("shell_pair_threshold"), 1e-10);
  auto [energy_spt, wfn_spt] = scf_solver_spt->run(water, 0, 1, "sto-3g");

  // Loosening the shell pair threshold on a small basis should not change
  // the result
  EXPECT_NEAR(energy_spt, energy_direct, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, InitialGuessRestart) {
  // ===== Water as restricted test =====
  auto water = testing::create_water_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "hf");

  // First calculation - let it converge normally
  auto [energy_first, wfn_first] = scf_solver->run(water, 0, 1, "def2-tzvp");
  auto orbitals_first = wfn_first->get_orbitals();

  // Verify we get the expected energy for HF/def2-tzvp
  EXPECT_NEAR(energy_first, -76.0205776517675, testing::scf_energy_tolerance);

  // Now restart with the converged orbitals as initial guess
  // Create a new solver instance since settings are locked after run
  auto scf_solver2 = ScfSolverFactory::create();
  scf_solver2->settings().set("method", "hf");
  scf_solver2->settings().set(
      "max_iterations", 2);  // 2 is minimum as need to check energy difference

  // Second calculation with initial guess
  auto [energy_second, wfn_second] =
      scf_solver2->run(water, 0, 1, orbitals_first);

  // Should get the same energy (within tight tolerance)
  EXPECT_NEAR(energy_first, energy_second, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, CustomElementMapBasisRotatedOrbitalInitialGuessRuns) {
  using namespace qdk::chemistry::utils;

  auto water = testing::create_water_structure();

  std::map<std::string, std::string> element_basis_map = {{"O", "sto-3g"},
                                                          {"H", "sto-3g"}};
  auto custom_basis = BasisSet::from_element_map(element_basis_map, water);

  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("convergence_threshold", 1e-2);
  auto [energy_first, wfn_first] = scf_solver->run(water, 0, 1, custom_basis);

  auto orbitals_first = wfn_first->get_orbitals();
  EXPECT_EQ(orbitals_first->get_basis_set()->get_name(), BasisSet::custom_name);

  auto [n_alpha, n_beta] = wfn_first->get_total_num_electrons();
  const size_t n_mo = orbitals_first->get_num_molecular_orbitals();
  const size_t n_virtual = n_mo - n_alpha;
  const size_t rotation_size = n_alpha * n_virtual;
  Eigen::VectorXd rotation_vector =
      Eigen::VectorXd::Constant(rotation_size, 0.01);

  auto rotated_orbitals =
      rotate_orbitals(orbitals_first, rotation_vector, n_alpha, n_beta);
  EXPECT_EQ(rotated_orbitals->get_basis_set()->get_name(),
            BasisSet::custom_name);

  auto scf_solver_restart = ScfSolverFactory::create();
  scf_solver_restart->settings().set("method", "hf");
  scf_solver_restart->settings().set("convergence_threshold", 1e-2);

  std::pair<double, std::shared_ptr<Wavefunction>> restart_result;
  EXPECT_NO_THROW({
    restart_result = scf_solver_restart->run(water, 0, 1, rotated_orbitals);
  });
  EXPECT_NE(restart_result.second, nullptr);
}

TEST_F(ScfTest, OxygenTripletInitialGuessRestart) {
  auto o2 = testing::create_o2_structure();
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "hf");

  // First calculation - let triplet converge normally
  auto [energy_o2_first, wfn_o2_first] = scf_solver->run(o2, 0, 3, "sto-3g");
  auto orbitals_o2_first = wfn_o2_first->get_orbitals();

  // Verify we get the expected energy for HF/STO-3G triplet
  EXPECT_NEAR(energy_o2_first, -147.633969643351,
              testing::scf_energy_tolerance);

  // Now restart with the converged orbitals as initial guess
  // Create a new solver instance since settings are locked after run
  auto scf_solver_restart = ScfSolverFactory::create();
  scf_solver_restart->settings().set("method", "hf");
  scf_solver_restart->settings().set(
      "max_iterations", 2);  // 2 is minimum as need to check energy difference

  // Second calculation with initial guess
  auto [energy_o2_second, wfn_o2_second] =
      scf_solver_restart->run(o2, 0, 3, orbitals_o2_first);

  // Should get the same energy (within tight tolerance)
  EXPECT_NEAR(energy_o2_first, energy_o2_second, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, AgHDef2SvpAtomicGuessWithEcp) {
  namespace qcs = qdk::chemistry::scf;
  auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
      *testing::create_agh_structure(), 0, 1);
  auto basis = qcs::BasisSet::from_database_json(
      molecule, "def2-svp", qcs::BasisMode::RAW, true, false);
  const auto nao = basis->num_atomic_orbitals;
  qcs::RowMajorMatrix density = qcs::RowMajorMatrix::Zero(nao, nao);
  qcs::get_atom_guess(*basis, *molecule, density);

  qcs::RowMajorMatrix overlap = qcs::RowMajorMatrix::Zero(nao, nao);
  qcs::OneBodyIntegral integrals(basis.get(), molecule.get(),
                                 qcs::mpi_default_input());
  integrals.overlap_integral(overlap.data());
  EXPECT_TRUE(density.allFinite());
  EXPECT_NEAR((density * overlap).trace(), 20.0,
              testing::numerical_zero_tolerance);
}

TEST_F(ScfTest, AgHDef2SvpWithEcp) {
  // Test AgH with def2-svp basis set (includes ECP for Ag)
  auto agh = testing::create_agh_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set def2-svp basis which includes ECP for Ag
  scf_solver->settings().set("method", "hf");

  // Run SCF calculation - AgH has 48 electrons (Ag: 47, H: 1)
  // but with ECP, Ag has 19 valence electrons, so total is 20 electrons
  auto [energy, wfn] = scf_solver->run(agh, 0, 1, "def2-svp");
  auto orbitals = wfn->get_orbitals();

  // Verify the calculation completed successfully
  EXPECT_TRUE(orbitals->is_restricted());
  EXPECT_TRUE(orbitals->has_basis_set());

  // Verify basis set includes ECP information
  auto basis_set = orbitals->get_basis_set();
  EXPECT_TRUE(basis_set->has_ecp_shells());

  // Check that ECP is properly configured for Ag
  // def2-svp has 4 ECP shells for Ag
  EXPECT_EQ(basis_set->get_num_ecp_shells(), 4);

  // Verify ECP name matches the basis set
  EXPECT_EQ(basis_set->get_ecp_name(), "def2-svp");

  // Check ECP electrons configuration
  EXPECT_TRUE(basis_set->has_ecp_electrons());
  auto ecp_electrons = basis_set->get_ecp_electrons();
  EXPECT_EQ(ecp_electrons.size(), 2);  // Two atoms: Ag and H
  EXPECT_EQ(ecp_electrons[0], 28);  // Ag has 28 core electrons replaced by ECP
  EXPECT_EQ(ecp_electrons[1], 0);   // H has no ECP (0 core electrons)

  const auto& nuclear_charges = agh->get_nuclear_charges();
  ASSERT_EQ(nuclear_charges.size(), 2);
  EXPECT_DOUBLE_EQ(nuclear_charges(0), 47.0);
  EXPECT_DOUBLE_EQ(nuclear_charges(1), 1.0);

  const auto effective_charges = basis_set->get_effective_nuclear_charges();
  ASSERT_EQ(effective_charges.size(), 2);
  EXPECT_DOUBLE_EQ(effective_charges(0), 19.0);
  EXPECT_DOUBLE_EQ(effective_charges(1), 1.0);

  const double bond_length =
      (agh->get_atom_coordinates(1) - agh->get_atom_coordinates(0)).norm();
  const double expected_nuclear_repulsion = 47.0 / bond_length;
  const double expected_effective_nuclear_repulsion = 19.0 / bond_length;
  EXPECT_NEAR(agh->calculate_nuclear_repulsion_energy(),
              expected_nuclear_repulsion, testing::numerical_zero_tolerance);
  EXPECT_NEAR(basis_set->calculate_effective_nuclear_repulsion_energy(),
              expected_effective_nuclear_repulsion,
              testing::numerical_zero_tolerance);

  auto hamiltonian_constructor = HamiltonianConstructorFactory::create();
  auto hamiltonian = hamiltonian_constructor->run(orbitals);
  EXPECT_NEAR(hamiltonian->get_core_energy(),
              expected_effective_nuclear_repulsion,
              testing::scf_energy_tolerance);

  Ansatz mean_field_ansatz(hamiltonian, wfn);
  EXPECT_NEAR(mean_field_ansatz.calculate_energy(), energy,
              testing::scf_energy_tolerance);
  EXPECT_NEAR(mean_field_ansatz.calculate_energy(), -146.62430815169887,
              testing::scf_energy_tolerance);

  // Check electron count - with ECP, should have 20 valence electrons
  auto [occupations_alpha, occupations_beta] =
      wfn->get_total_orbital_occupations();
  double total_electrons = occupations_alpha.sum() + occupations_beta.sum();
  EXPECT_NEAR(total_electrons, 20.0, testing::numerical_zero_tolerance);

  auto restart_solver = ScfSolverFactory::create();
  restart_solver->settings().set("method", "hf");
  restart_solver->settings().set("max_iterations", 2);
  auto [restart_energy, restart_wfn] = restart_solver->run(agh, 0, 1, orbitals);

  EXPECT_NEAR(restart_energy, energy, testing::scf_energy_tolerance);
  auto [restart_n_alpha, restart_n_beta] =
      restart_wfn->get_total_num_electrons();
  EXPECT_EQ(restart_n_alpha, 10);
  EXPECT_EQ(restart_n_beta, 10);

  // Verify ECP angular momentum types are present
  // def2-svp ECP for Ag includes different angular momentum shells
  auto ecp_shells = basis_set->get_ecp_shells();
  EXPECT_EQ(ecp_shells.size(), 4);

  // Verify ECP shells belong to the correct atom (Ag is atom 0)
  for (const auto& shell : ecp_shells) {
    EXPECT_EQ(shell.atom_index, 0);  // All ECP shells should be for Ag
  }

  // Verify that H (atom 1) has no ECP shells
  auto h_ecp_shells = basis_set->get_ecp_shells_for_atom(1);
  EXPECT_EQ(h_ecp_shells.size(), 0);

  // Verify Ag (atom 0) has all the ECP shells
  auto ag_ecp_shells = basis_set->get_ecp_shells_for_atom(0);
  EXPECT_EQ(ag_ecp_shells.size(), 4);

  // Verify ECP shells have various angular momentum types
  // def2-svp ECP for Ag should have different angular momentum values
  std::set<int> angular_momenta;
  for (const auto& shell : ag_ecp_shells) {
    angular_momenta.insert(shell.get_angular_momentum());
  }
  EXPECT_GT(angular_momenta.size(),
            1);  // Should have multiple angular momentum types
}

TEST_F(ScfTest, AgHBasisSetRoundTripSerialization) {
  // Test that basis set with ECP can be serialized and deserialized
  // This tests both to_json() and from_serialized_json() methods,
  // specifically covering ECP data preservation
  auto agh = testing::create_agh_structure();
  auto scf_solver = ScfSolverFactory::create();

  // Set def2-svp basis which includes ECP for Ag
  scf_solver->settings().set("method", "hf");

  // Run SCF calculation to get original basis set with ECP
  auto [energy1, wfn1] = scf_solver->run(agh, 0, 1, "def2-svp");
  auto orbitals1 = wfn1->get_orbitals();
  auto basis_set1 = orbitals1->get_basis_set();

  // Save basis set to JSON file
  std::string temp_json_file = "temp_test.basis_set.json";
  basis_set1->to_json_file(temp_json_file);

  // Load basis set from JSON file
  auto basis_set2 = BasisSet::from_json_file(temp_json_file);

  // Clean up temp file
  std::filesystem::remove(temp_json_file);

  // Verify the loaded basis set has the same properties as the original
  EXPECT_STREQ(basis_set2->get_name().c_str(), basis_set1->get_name().c_str());
  EXPECT_EQ(basis_set2->get_num_shells(), basis_set1->get_num_shells());
  EXPECT_EQ(basis_set2->get_num_atomic_orbitals(),
            basis_set1->get_num_atomic_orbitals());
  EXPECT_EQ(basis_set2->get_num_atoms(), basis_set1->get_num_atoms());

  // Verify ECP data is preserved
  EXPECT_TRUE(basis_set2->has_ecp_shells());
  EXPECT_EQ(basis_set2->get_num_ecp_shells(), basis_set1->get_num_ecp_shells());
  EXPECT_STREQ(basis_set2->get_ecp_name().c_str(),
               basis_set1->get_ecp_name().c_str());

  // Verify ECP electrons are correctly deserialized
  EXPECT_TRUE(basis_set2->has_ecp_electrons());
  auto ecp_electrons1 = basis_set1->get_ecp_electrons();
  auto ecp_electrons2 = basis_set2->get_ecp_electrons();
  EXPECT_EQ(ecp_electrons2.size(), ecp_electrons1.size());
  EXPECT_EQ(ecp_electrons2[0], 28);  // Ag has 28 core electrons
  EXPECT_EQ(ecp_electrons2[1], 0);   // H has no ECP

  // Verify ECP shells are correctly deserialized
  auto ecp_shells1 = basis_set1->get_ecp_shells();
  auto ecp_shells2 = basis_set2->get_ecp_shells();
  EXPECT_EQ(ecp_shells2.size(), ecp_shells1.size());
  EXPECT_EQ(ecp_shells2.size(), 4);  // 4 ECP shells for Ag

  // Verify each ECP shell is correctly deserialized
  for (size_t i = 0; i < ecp_shells2.size(); ++i) {
    EXPECT_EQ(ecp_shells2[i].atom_index, ecp_shells1[i].atom_index);
    EXPECT_EQ(ecp_shells2[i].get_angular_momentum(),
              ecp_shells1[i].get_angular_momentum());
    EXPECT_EQ(ecp_shells2[i].get_num_atomic_orbitals(),
              ecp_shells1[i].get_num_atomic_orbitals());
  }

  // Verify ECP shells for individual atoms are correctly preserved
  auto ag_ecp_shells2 = basis_set2->get_ecp_shells_for_atom(0);
  EXPECT_EQ(ag_ecp_shells2.size(), 4);  // Ag should have 4 ECP shells

  auto h_ecp_shells2 = basis_set2->get_ecp_shells_for_atom(1);
  EXPECT_EQ(h_ecp_shells2.size(), 0);  // H should have no ECP shells

  // Verify regular shells are also preserved
  auto shells1 = basis_set1->get_shells();
  auto shells2 = basis_set2->get_shells();
  EXPECT_EQ(shells2.size(), shells1.size());

  // Verify the basis set structure can be used to create valid orbitals
  const auto& coeff_alpha =
      orbitals1->coefficients()->block({axes::alpha(), axes::alpha()});
  const auto& coeff_beta =
      orbitals1->coefficients()->block({axes::beta(), axes::beta()});
  const auto& energies_alpha = orbitals1->energies()->block({axes::alpha()});
  const auto& energies_beta = orbitals1->energies()->block({axes::beta()});
  auto overlap = orbitals1->get_overlap_matrix();

  // Create orbitals with the deserialized basis set - this validates
  // that the basis set is fully functional
  auto orbitals2 = std::make_shared<Orbitals>(coeff_alpha, energies_alpha,
                                              overlap, basis_set2);

  EXPECT_TRUE(orbitals2->has_basis_set());
  EXPECT_EQ(orbitals2->get_basis_set()->get_name(), "def2-svp");
}

TEST_F(ScfTest, AgHBasisSetEcpConversion) {
  // Test ECP conversion
  auto agh = testing::create_agh_structure();
  auto scf_solver = ScfSolverFactory::create();

  scf_solver->settings().set("method", "hf");

  auto [energy, wfn] = scf_solver->run(agh, 0, 1, "def2-svp");
  auto orbitals = wfn->get_orbitals();
  auto basis_set = orbitals->get_basis_set();

  // Test ECP shell conversion
  EXPECT_TRUE(basis_set->has_ecp_shells());
  EXPECT_EQ(basis_set->get_num_ecp_shells(), 4);

  auto ecp_shells = basis_set->get_ecp_shells();
  EXPECT_EQ(ecp_shells.size(), 4);

  // Verify ECP shells have correct structure
  for (const auto& shell : ecp_shells) {
    // Each ECP shell should belong to atom 0 (Ag)
    EXPECT_EQ(shell.atom_index, 0);

    // ECP shells should have exponents, coefficients, and rpowers
    const auto& exponents = shell.exponents;
    const auto& coefficients = shell.coefficients;
    const auto& rpowers = shell.rpowers;

    EXPECT_GT(exponents.size(), 0);
    EXPECT_EQ(exponents.size(), coefficients.size());
    EXPECT_EQ(exponents.size(), rpowers.size());

    // Verify all exponents are positive (physical constraint)
    for (int i = 0; i < exponents.size(); ++i) {
      EXPECT_GT(exponents[i], 0.0);
    }

    // Verify rpowers are non-negative integers (r^n where n >= 0)
    for (int i = 0; i < rpowers.size(); ++i) {
      EXPECT_GE(rpowers[i], 0);
    }
  }

  // Test ECP metadata conversion
  // Verify ECP name was set correctly
  EXPECT_EQ(basis_set->get_ecp_name(), "def2-svp");

  // Verify per-atom ECP electrons vector was built correctly
  auto ecp_electrons = basis_set->get_ecp_electrons();
  EXPECT_EQ(ecp_electrons.size(), 2);  // 2 atoms: Ag and H

  // Ag (atom 0) should have 28 core electrons replaced by ECP
  EXPECT_EQ(ecp_electrons[0], 28);

  // H (atom 1) should have 0 core electrons (no ECP)
  EXPECT_EQ(ecp_electrons[1], 0);

  // Verify the total ECP electron count
  // Total electrons: Ag=47, H=1 -> 48 total
  // With ECP: Ag has 28 core electrons removed -> 19 valence
  // So total valence electrons = 19 (Ag) + 1 (H) = 20
  size_t total_ecp_electrons = 0;
  for (size_t ecp : ecp_electrons) {
    total_ecp_electrons += ecp;
  }
  EXPECT_EQ(total_ecp_electrons, 28);

  // Verify the orbital count is consistent with valence electrons
  // With 20 valence electrons and restricted calculation, we expect 10 occupied
  // orbitals
  const auto& coeff_alpha =
      orbitals->coefficients()->block({axes::alpha(), axes::alpha()});
  const auto& coeff_beta =
      orbitals->coefficients()->block({axes::beta(), axes::beta()});
  EXPECT_EQ(coeff_alpha.rows(), basis_set->get_num_atomic_orbitals());
}

TEST_F(ScfTest, AgHBasisSetEcpJsonRoundTrip) {
  auto agh = testing::create_agh_structure();
  auto scf_solver = ScfSolverFactory::create();

  scf_solver->settings().set("method", "hf");

  auto [energy, wfn] = scf_solver->run(agh, 0, 1, "def2-svp");
  auto orbitals = wfn->get_orbitals();
  auto basis_set = orbitals->get_basis_set();

  // Serialize to JSON using convert_to_json
  auto json = qdk::chemistry::utils::microsoft::convert_to_json(*basis_set);

  // Verify ECP shells are present in JSON
  EXPECT_TRUE(json.contains("ecp_shells"));
  auto ecp_shells_json = json["ecp_shells"];
  EXPECT_EQ(ecp_shells_json.size(), 4);

  // Each ECP shell should have rpowers field
  for (const auto& shell_json : ecp_shells_json) {
    EXPECT_TRUE(shell_json.contains("rpowers"));
    EXPECT_TRUE(shell_json.contains("atom"));
    EXPECT_TRUE(shell_json.contains("am"));
    EXPECT_TRUE(shell_json.contains("exp"));
    EXPECT_TRUE(shell_json.contains("coeff"));
  }

  EXPECT_TRUE(json.contains("atom_ecp_electrons"));
  EXPECT_EQ(json["atom_ecp_electrons"], std::vector<size_t>({28, 0}));
  EXPECT_FALSE(json.contains("element_ecp_electrons"));

  // Verify nuclear_charges transformation
  EXPECT_TRUE(json.contains("atoms"));
  auto atoms_json = json["atoms"];
  EXPECT_EQ(atoms_json.size(), 2);  // Ag and H

  std::vector<unsigned> expected_atoms = {47, 1};  // Ag, H
  std::vector<unsigned> actual_atoms = atoms_json;
  EXPECT_EQ(actual_atoms, expected_atoms);

  // Verify the complete JSON structure matches the template
  EXPECT_TRUE(json.contains("name"));
  EXPECT_EQ(json["name"], "def2-svp");

  EXPECT_TRUE(json.contains("pure"));
  EXPECT_EQ(json["pure"], true);

  EXPECT_TRUE(json.contains("mode"));
  EXPECT_EQ(json["mode"], "RAW");

  EXPECT_TRUE(json.contains("num_atomic_orbitals"));
  EXPECT_EQ(json["num_atomic_orbitals"], basis_set->get_num_atomic_orbitals());

  EXPECT_TRUE(json.contains("electron_shells"));
  auto electron_shells_json = json["electron_shells"];
  EXPECT_GT(electron_shells_json.size(), 0);

  auto internal_basis =
      qdk::chemistry::utils::microsoft::convert_basis_set_from_qdk(*basis_set);
  auto legacy_json = internal_basis->to_json();
  legacy_json.erase("atom_ecp_electrons");
  legacy_json["element_ecp_electrons"] = std::vector<int>({47, 28});
  auto legacy_basis = qdk::chemistry::scf::BasisSet::from_serialized_json(
      internal_basis->mol, legacy_json);
  EXPECT_EQ(legacy_basis->atom_ecp_electrons, std::vector<int>({28, 0}));
}

TEST_F(ScfTest, SameElementAtomsPreserveDistinctEcpTreatment) {
  std::vector<Eigen::Vector3d> coordinates = {
      {0.0, 0.0, 0.0},
      {5.0, 0.0, 0.0},
  };
  std::vector<Element> elements = {Element::Ag, Element::Ag};
  auto structure = std::make_shared<Structure>(coordinates, elements);
  auto basis_set = BasisSet::from_index_map(
      std::map<size_t, std::string>{{0, "def2-svp"}, {1, "ano-rcc"}},
      structure);

  ASSERT_EQ(basis_set->get_ecp_electrons(), std::vector<size_t>({28, 0}));

  auto json = qdk::chemistry::utils::microsoft::convert_to_json(*basis_set);
  EXPECT_EQ(json["atom_ecp_electrons"], std::vector<size_t>({28, 0}));
  EXPECT_FALSE(json.contains("element_ecp_electrons"));

  auto internal_basis =
      qdk::chemistry::utils::microsoft::convert_basis_set_from_qdk(*basis_set);
  EXPECT_EQ(internal_basis->atom_ecp_electrons, std::vector<int>({28, 0}));
  EXPECT_EQ(internal_basis->mol->atomic_charges,
            std::vector<uint64_t>({19, 47}));
  EXPECT_EQ(internal_basis->get_n_ecp_electrons(), 28);
  EXPECT_EQ(internal_basis->mol->n_electrons, 66);
  EXPECT_FALSE(internal_basis->to_json().contains("element_ecp_electrons"));

  auto round_tripped =
      qdk::chemistry::utils::microsoft::convert_basis_set_to_qdk(
          *internal_basis);
  EXPECT_EQ(round_tripped.get_ecp_electrons(), std::vector<size_t>({28, 0}));

  internal_basis->atom_ecp_electrons[0] = -1;
  EXPECT_THROW(qdk::chemistry::utils::microsoft::convert_basis_set_to_qdk(
                   *internal_basis),
               std::runtime_error);
  internal_basis->atom_ecp_electrons[0] = 48;
  EXPECT_THROW(qdk::chemistry::utils::microsoft::convert_basis_set_to_qdk(
                   *internal_basis),
               std::runtime_error);
}

TEST_F(ScfTest, AgHEcpShellIndices) {
  // Test ECP shell index retrieval methods
  auto agh = testing::create_agh_structure();
  auto scf_solver = ScfSolverFactory::create();

  scf_solver->settings().set("method", "hf");

  auto [energy, wfn] = scf_solver->run(agh, 0, 1, "def2-svp");
  auto orbitals = wfn->get_orbitals();
  auto basis_set = orbitals->get_basis_set();

  // Test get_ecp_shell_indices_for_atom
  // Ag (atom 0) should have ECP shells
  auto ag_ecp_indices = basis_set->get_ecp_shell_indices_for_atom(0);
  EXPECT_EQ(ag_ecp_indices.size(), 4);  // def2-svp has 4 ECP shells for Ag

  // All indices should be valid (< total number of ECP shells)
  for (size_t idx : ag_ecp_indices) {
    EXPECT_LT(idx, basis_set->get_num_ecp_shells());
  }

  // H (atom 1) should have no ECP shells
  auto h_ecp_indices = basis_set->get_ecp_shell_indices_for_atom(1);
  EXPECT_EQ(h_ecp_indices.size(), 0);

  // Test get_ecp_shell_indices_for_orbital_type
  // Get all ECP shells to determine which orbital types are present
  auto ecp_shells = basis_set->get_ecp_shells();
  std::map<OrbitalType, size_t> orbital_type_counts;

  for (const auto& shell : ecp_shells) {
    int l = shell.get_angular_momentum();
    OrbitalType type;
    if (l == -1) {
      type = OrbitalType::UL;  // Local potential
    } else if (l == 0) {
      type = OrbitalType::S;
    } else if (l == 1) {
      type = OrbitalType::P;
    } else if (l == 2) {
      type = OrbitalType::D;
    } else if (l == 3) {
      type = OrbitalType::F;
    } else if (l == 4) {
      type = OrbitalType::G;
    } else if (l == 5) {
      type = OrbitalType::H;
    } else if (l == 6) {
      type = OrbitalType::I;
    } else {
      continue;  // Skip unknown types
    }
    orbital_type_counts[type]++;
  }

  // Test that we can retrieve shells by orbital type
  EXPECT_GT(orbital_type_counts.size(), 0);
  EXPECT_EQ(orbital_type_counts[OrbitalType::UL], 1);

  for (const auto& [orbital_type, expected_count] : orbital_type_counts) {
    auto indices =
        basis_set->get_ecp_shell_indices_for_orbital_type(orbital_type);
    EXPECT_EQ(indices.size(), expected_count);

    // Verify all indices are valid
    for (size_t idx : indices) {
      EXPECT_LT(idx, basis_set->get_num_ecp_shells());
      // Verify the shell at this index has the correct orbital type
      auto shell = ecp_shells[idx];
      int l = shell.get_angular_momentum();
      if (orbital_type == OrbitalType::UL) {
        EXPECT_EQ(l, -1);
      } else {
        EXPECT_EQ(l, static_cast<int>(orbital_type));
      }
    }
  }

  // Test get_ecp_shell_indices_for_atom_and_orbital_type
  for (const auto& [orbital_type, _] : orbital_type_counts) {
    // Get indices for Ag (atom 0) with this orbital type
    auto ag_type_indices =
        basis_set->get_ecp_shell_indices_for_atom_and_orbital_type(
            0, orbital_type);

    // Should be a subset of both atom 0 shells and orbital type shells
    auto ag_all_indices = basis_set->get_ecp_shell_indices_for_atom(0);
    auto type_all_indices =
        basis_set->get_ecp_shell_indices_for_orbital_type(orbital_type);

    EXPECT_LE(ag_type_indices.size(), ag_all_indices.size());
    EXPECT_LE(ag_type_indices.size(), type_all_indices.size());

    // Verify each index is in both sets
    for (size_t idx : ag_type_indices) {
      EXPECT_TRUE(std::find(ag_all_indices.begin(), ag_all_indices.end(),
                            idx) != ag_all_indices.end());
      EXPECT_TRUE(std::find(type_all_indices.begin(), type_all_indices.end(),
                            idx) != type_all_indices.end());

      // Verify the shell matches both criteria
      auto shell = ecp_shells[idx];
      EXPECT_EQ(shell.atom_index, 0);
      int l = shell.get_angular_momentum();
      if (orbital_type == OrbitalType::UL) {
        EXPECT_EQ(l, -1);
      } else {
        EXPECT_EQ(l, static_cast<int>(orbital_type));
      }
    }

    // H (atom 1) should have no ECP shells for any orbital type
    auto h_type_indices =
        basis_set->get_ecp_shell_indices_for_atom_and_orbital_type(
            1, orbital_type);
    EXPECT_EQ(h_type_indices.size(), 0);
  }
}

TEST_F(ScfTest, H2ScanDIISNumericalStability) {
  // Test that SCF handles numerical edge cases in H2 bond scans
  // This reproduces issues found with exact floating-point values from linspace
  // where b_max can become zero in DIIS extrapolation

  // Helper lambda to generate linspace values like numpy
  auto linspace = [](double start, double stop, size_t num) {
    std::vector<double> result(num);
    if (num == 1) {
      result[0] = start;
      return result;
    }
    double step = (stop - start) / (num - 1);
    for (size_t i = 0; i < num; ++i) {
      result[i] = start + i * step;
    }
    return result;
  };

  auto full_linspace = linspace(0.5, 5.0, 100);
  std::vector<double> test_lengths = {
      full_linspace[3],                            // b_max = 0 in DIIS
      std::round(full_linspace[3] * 1e15) / 1e15,  // b_max approx 0 in DIIS
      full_linspace[0]                             // b_max != 0 in DIIS
  };
  std::vector<double> expected_energies = {
      -0.7383108980408086,  // full_linspace[3]
      -0.7383108980408086,  // rounded full_linspace[3]
      -0.4033264392907958   // full_linspace[0]
  };

  auto scf_solver = ScfSolverFactory::create();

  std::vector<std::string> symbols = {"H", "H"};
  for (size_t i = 0; i < test_lengths.size(); ++i) {
    std::vector<Eigen::Vector3d> coordinates = {
        Eigen::Vector3d(0.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 0.0, test_lengths[i])};

    auto structure = std::make_shared<Structure>(coordinates, symbols);
    auto [energy, wavefunction] = scf_solver->run(structure, 0, 1, "sto-3g");

    EXPECT_NEAR(energy, expected_energies[i], testing::scf_energy_tolerance);
  }
}

TEST_F(ScfTest, AtomInitGuessEnergyConvergence) {
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("method", "hf");
  std::vector<std::string> basis_names = {"def2-tzvp"};
  std::vector<std::string> singlet_elements = {"He", "Be", "C",
                                               "Fe", "Sr", "Pt"};
  std::vector<std::string> multiplet_elements = {"N",  "Na", "Y",
                                                 "In", "Au", "Rb"};

  for (const auto& basis_name : basis_names) {
    for (const auto& element : singlet_elements) {
      // structure
      std::vector<std::string> symbols = {element};
      std::vector<Eigen::Vector3d> coordinates = {
          Eigen::Vector3d(0.0, 0.0, 0.0)};
      auto structure = std::make_shared<Structure>(coordinates, symbols);

      // standard
      auto basis = BasisSet::from_basis_name(basis_name, structure);
      auto [energy, wavefunction] = scf_solver->run(structure, 0, 1, basis);

      // custom
      std::map<std::string, std::string> element_basis_map = {
          {element, basis_name}};
      auto basis_custom =
          BasisSet::from_element_map(element_basis_map, structure);
      auto [energy_cust, wavefunction_cust] =
          scf_solver->run(structure, 0, 1, basis_custom);

      EXPECT_NEAR(energy, energy_cust, testing::scf_energy_tolerance)
          << "Failed for element: " << element << " with basis: " << basis_name;
    }
  }

  for (const auto& basis_name : basis_names) {
    for (const auto& element : multiplet_elements) {
      // structure
      std::vector<std::string> symbols = {element};
      std::vector<Eigen::Vector3d> coordinates = {
          Eigen::Vector3d(0.0, 0.0, 0.0)};
      auto structure = std::make_shared<Structure>(coordinates, symbols);

      // standard
      auto basis = BasisSet::from_basis_name(basis_name, structure);
      auto [energy, wavefunction] = scf_solver->run(structure, 0, 2, basis);

      // custom
      std::map<std::string, std::string> element_basis_map = {
          {element, basis_name}};
      auto basis_custom =
          BasisSet::from_element_map(element_basis_map, structure);
      auto [energy_cust, wavefunction_cust] =
          scf_solver->run(structure, 0, 2, basis_custom);

      EXPECT_NEAR(energy, energy_cust, testing::scf_energy_tolerance)
          << "Failed for element: " << element << " with basis: " << basis_name;
    }
  }
}

/**
 * @brief Test SCF on H+ ion (zero electron edge case)
 *
 */
TEST_F(ScfTest, HydrogenIon_CCPVDZ_SCF) {
  // Create structure for H+ ion
  auto h_ion = testing::create_hydrogen_structure();

  // Run SCF for H+ ion (charge=1, spin_multiplicity=1)
  auto scf_solver = ScfSolverFactory::create();
  scf_solver->settings().set("scf_type", std::string("auto"));
  scf_solver->settings().set("enable_gdm", true);
  auto [E_HF, wfn_HF] = scf_solver->run(h_ion, 1, 1, "cc-pvdz");
  EXPECT_NEAR(E_HF, 0.0, testing::scf_energy_tolerance);
}

TEST_F(ScfTest, C4H_ROHF_LinearlyDependentAO) {
  using qdk::chemistry::utils::Logger;
  using qdk::chemistry::utils::LogLevel;
  std::ostringstream messages;
  auto logger = Logger::get();
  LoggerGuard guard{logger, logger->sinks(), Logger::get_global_level()};
  logger->sinks().push_back(
      std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
  Logger::set_global_level(LogLevel::info);

  std::vector<Eigen::Vector3d> coordinates = {{0.0, 0.0, -1.06},
                                              {0.0, 0.0, 0.0},
                                              {0.0, 0.0, 1.30},
                                              {0.0, 0.0, 2.60},
                                              {0.0, 0.0, 3.90}};
  for (auto& coordinate : coordinates) {
    coordinate *= qdk::chemistry::constants::angstrom_to_bohr;
  }
  auto structure = std::make_shared<Structure>(
      coordinates, std::vector<std::string>{"H", "C", "C", "C", "C"});
  auto scf_solver = ScfSolverFactory::create("qdk");
  scf_solver->settings().set("method", "hf");
  scf_solver->settings().set("scf_type", "restricted");
  scf_solver->settings().set("nthreads", 1);
  scf_solver->settings().set("enable_gdm", true);
  scf_solver->settings().set("gdm_max_diis_iteration", 5);
  auto [energy, wavefunction] =
      scf_solver->run(structure, 0, 2, "d-aug-cc-pvdz");
  const auto orbitals = wavefunction->get_orbitals();

  EXPECT_NE(messages.str().find("Switching from DIIS to GDM"),
            std::string::npos)
      << "The linearly dependent ROHF regression must exercise GDM.";
  EXPECT_TRUE(orbitals->is_restricted());
  EXPECT_EQ(orbitals->get_num_atomic_orbitals(), 141);
  EXPECT_EQ(orbitals->get_num_molecular_orbitals(), 139);
  // PySCF ROHF reference with the same 1e-6 overlap cutoff.
  EXPECT_NEAR(energy, -151.81510534420579, testing::scf_energy_tolerance);
}

// Regression test for #832: verify direct ERI screening includes the beta
// density block in both build_JK and get_gradients by swapping (I, 0) and
// (0, I) spin densities on H2/sto-3g.
TEST_F(ScfTest, DirectEriBetaOnlyDensityMatchesAlphaOnly) {
  namespace qcs = qdk::chemistry::scf;
  auto h2 = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.4}},
      std::vector<std::string>{"H", "H"});
  auto mol = qdk::chemistry::utils::microsoft::convert_to_molecule(*h2, 0, 1);
  auto basis = qcs::BasisSet::from_database_json(
      mol, "sto-3g", qcs::BasisMode::PSI4, /*pure=*/true);

  qcs::SCFConfig cfg{};
  cfg.mpi = qcs::ParallelConfig{1, 0, 1, 0};
  cfg.scf_orbital_type = qcs::SCFOrbitalType::Unrestricted;
  cfg.eri.method = qcs::ERIMethod::Libint2Direct;
  cfg.eri.eri_threshold = 1e-12;
  auto eri = qcs::ERI::create(*basis, cfg, 0.0);

  const int nbf = basis->num_atomic_orbitals;
  qcs::RowMajorMatrix P_a = qcs::RowMajorMatrix::Zero(2 * nbf, nbf);
  qcs::RowMajorMatrix P_b = qcs::RowMajorMatrix::Zero(2 * nbf, nbf);
  P_a.topRows(nbf).setIdentity();
  P_b.bottomRows(nbf).setIdentity();

  qcs::RowMajorMatrix J_a(2 * nbf, nbf), K_a(2 * nbf, nbf);
  qcs::RowMajorMatrix J_b(2 * nbf, nbf), K_b(2 * nbf, nbf);
  eri->build_JK(P_a.data(), J_a.data(), K_a.data(), 1.0, 0.0, 0.0);
  eri->build_JK(P_b.data(), J_b.data(), K_b.data(), 1.0, 0.0, 0.0);
  EXPECT_GT(J_a.topRows(nbf).cwiseAbs().maxCoeff(), 1.0);
  EXPECT_GT(K_a.topRows(nbf).cwiseAbs().maxCoeff(), 1.0);
  EXPECT_TRUE(J_b.topRows(nbf).isZero(1e-12));
  EXPECT_TRUE(K_b.topRows(nbf).isZero(1e-12));
  EXPECT_TRUE(J_b.bottomRows(nbf).isApprox(J_a.topRows(nbf), 1e-12));
  EXPECT_TRUE(K_b.bottomRows(nbf).isApprox(K_a.topRows(nbf), 1e-12));

  qcs::RowMajorMatrix dJ_a = qcs::RowMajorMatrix::Zero(3, 2);
  qcs::RowMajorMatrix dK_a = qcs::RowMajorMatrix::Zero(3, 2);
  qcs::RowMajorMatrix dJ_b = qcs::RowMajorMatrix::Zero(3, 2);
  qcs::RowMajorMatrix dK_b = qcs::RowMajorMatrix::Zero(3, 2);
  eri->get_gradients(P_a.data(), dJ_a.data(), dK_a.data(), 1.0, 0.0, 0.0);
  eri->get_gradients(P_b.data(), dJ_b.data(), dK_b.data(), 1.0, 0.0, 0.0);
  EXPECT_GT(dJ_a.cwiseAbs().maxCoeff(), 0.1);
  EXPECT_GT(dK_a.cwiseAbs().maxCoeff(), 0.1);
  EXPECT_TRUE(dJ_b.isApprox(dJ_a, 1e-12));
  EXPECT_TRUE(dK_b.isApprox(dK_a, 1e-12));
}

// Regression test for #832: verify default direct incremental-Fock SCF agrees
// with incore ERI on open-shell atoms where delta P_alpha vanishes before
// delta P_beta converges.
TEST_F(ScfTest, OpenShellDirectEriMatchesIncore) {
  struct Case {
    const char* symbol;
    const char* scf_type;
  };
  for (const auto& c : std::array<Case, 3>{{{"Li", "unrestricted"},
                                            {"Na", "unrestricted"},
                                            {"Li", "restricted"}}}) {
    SCOPED_TRACE(std::string(c.symbol) + " " + c.scf_type);
    auto atom = std::make_shared<Structure>(
        std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
        std::vector<std::string>{c.symbol});
    auto run = [&](const char* eri_method) {
      auto solver = ScfSolverFactory::create("qdk");
      solver->settings().set("method", "hf");
      solver->settings().set("scf_type", c.scf_type);
      solver->settings().set("eri_method", eri_method);
      solver->settings().set("nthreads", 1);
      return solver->run(atom, 0, 2, "sto-3g").first;
    };
    double e_direct = 0.0;
    double e_incore = 0.0;
    EXPECT_NO_THROW(e_direct = run("direct"));
    EXPECT_NO_THROW(e_incore = run("incore"));
    EXPECT_NEAR(e_direct, e_incore, testing::scf_energy_tolerance);
  }
}

TEST_F(ScfTest, ReturnedEnergyMatchesOrbitalsAcrossMethodsAndSpins) {
  auto water = testing::create_water_structure();
  auto oh = testing::create_oh_structure();
  auto hamiltonian_constructor = HamiltonianConstructorFactory::create("qdk");

  struct Case {
    const char* label;
    std::shared_ptr<Structure> structure;
    int multiplicity;
    const char* scf_type;
    bool enable_gdm;
    int gdm_max_diis_iteration;
  };

  const std::vector<Case> cases = {
      {"rhf_diis", water, 1, "restricted", false, 50},
      {"rhf_diis_gdm", water, 1, "restricted", true, 50},
      {"rhf_gdm_engaged", water, 1, "restricted", true, 2},
      {"rohf_diis", oh, 2, "restricted", false, 50},
      {"rohf_diis_gdm", oh, 2, "restricted", true, 2},
      {"uhf_diis", oh, 2, "unrestricted", false, 50},
      {"uhf_diis_gdm", oh, 2, "unrestricted", true, 2},
  };

  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.label);
    auto solver = ScfSolverFactory::create("qdk");
    solver->settings().set("method", "hf");
    solver->settings().set("scf_type", std::string(test_case.scf_type));
    solver->settings().set("convergence_threshold", 1e-3);
    solver->settings().set("enable_gdm", test_case.enable_gdm);
    solver->settings().set("gdm_max_diis_iteration",
                           test_case.gdm_max_diis_iteration);
    auto [energy, wavefunction] =
        solver->run(test_case.structure, 0, test_case.multiplicity, "cc-pvdz");

    auto hamiltonian =
        hamiltonian_constructor->run(wavefunction->get_orbitals());
    Ansatz mean_field_ansatz(hamiltonian, wavefunction);
    EXPECT_NEAR(mean_field_ansatz.calculate_energy(), energy, 1e-9);

    const auto orbitals = wavefunction->get_orbitals();
    ASSERT_TRUE(orbitals->has_energies());
    const auto& eps_alpha = orbitals->energies()->block({axes::alpha()});
    const auto& eps_beta = orbitals->energies()->block({axes::beta()});
    EXPECT_TRUE(eps_alpha.allFinite());
    EXPECT_TRUE(eps_beta.allFinite());
    EXPECT_GT(eps_alpha.cwiseAbs().maxCoeff(), 0.0);
  }
}

TEST_F(ScfTest, DampedDiisReturnedEnergyMatchesOrbitals) {
  namespace qcs = qdk::chemistry::scf;
  auto water = testing::create_water_structure();
  auto molecule =
      qdk::chemistry::utils::microsoft::convert_to_molecule(*water, 0, 1);

  for (const auto method :
       {qcs::SCFAlgorithmName::DIIS, qcs::SCFAlgorithmName::DIIS_GDM}) {
    SCOPED_TRACE(method == qcs::SCFAlgorithmName::DIIS ? "DIIS" : "DIIS_GDM");
    qcs::SCFConfig config{};
    config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
    config.basis = "cc-pvdz";
    config.scf_algorithm.method = method;
    config.scf_algorithm.max_iteration = 100;
    config.scf_algorithm.og_threshold = 1e-3;
    config.scf_algorithm.density_threshold = 1e-1;
    config.scf_algorithm.enable_damping = true;
    config.scf_algorithm.damping_factor = 0.5;
    config.scf_algorithm.damping_threshold = 0.0;
    config.density_init_method = qcs::DensityInitializationMethod::Atom;
    config.scf_orbital_type = qcs::SCFOrbitalType::Restricted;
    config.exc.xc_name = "hf";
    config.eri.method = qcs::ERIMethod::Libint2Direct;
    config.k_eri = config.eri;
    config.grad_eri = config.eri;

    qcs::SCFImpl solver(molecule, config);
    const auto& ctx = solver.run();
    ASSERT_TRUE(ctx.result.converged);

    const auto& C = solver.get_orbitals_matrix();
    const auto& P = solver.get_density_matrix();
    const auto& S = solver.overlap();
    const int n_occ = solver.get_num_electrons()[0];
    const auto C_occ = C.leftCols(n_occ);
    const qcs::RowMajorMatrix P_from_C = 2.0 * C_occ * C_occ.transpose();
    EXPECT_NEAR(P.cwiseProduct(S).sum(), 2.0 * n_occ, 1e-10);
    EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));

    const auto [orbital_energy, fock_from_C] =
        solver.evaluate_trial_density_energy_and_fock(P_from_C);
    EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
    EXPECT_TRUE(fock_from_C.isApprox(solver.get_fock_matrix(), 1e-9));

    const qcs::RowMajorMatrix commutator =
        fock_from_C * P_from_C * S - S * P_from_C * fock_from_C;
    const double og_error =
        commutator.lpNorm<Eigen::Infinity>() / solver.get_num_atomic_orbitals();
    EXPECT_LT(og_error, config.scf_algorithm.og_threshold);
  }
}

TEST_F(ScfTest, GdmNonAufbauMinimumPreservesOrbitalsMatchesEnergyAndWarns) {
  namespace qcs = qdk::chemistry::scf;
  using qdk::chemistry::utils::Logger;
  using qdk::chemistry::utils::LogLevel;

  std::ostringstream messages;
  auto logger = Logger::get();
  LoggerGuard guard{logger, logger->sinks(), Logger::get_global_level()};
  logger->sinks().push_back(
      std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
  Logger::set_global_level(LogLevel::warn);

  qcs::util::ScopedGAUXCCacheCleanup gauxc_cache_cleanup;
  auto oxygen = testing::create_oxygen_structure();
  auto molecule =
      qdk::chemistry::utils::microsoft::convert_to_molecule(*oxygen, 0, 1);

  qcs::SCFConfig config{};
  config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
  config.basis = "cc-pvdz";
  config.scf_algorithm.method = qcs::SCFAlgorithmName::DIIS_GDM;
  config.scf_algorithm.max_iteration = 100;
  config.scf_algorithm.og_threshold = 1e-7;
  config.scf_algorithm.density_threshold = 1e-5;
  config.density_init_method = qcs::DensityInitializationMethod::Atom;
  config.scf_orbital_type = qcs::SCFOrbitalType::Restricted;
  config.exc.xc_name = "PBE";
  config.eri.method = qcs::ERIMethod::Libint2Direct;
  config.k_eri = config.eri;
  config.grad_eri = config.eri;

  qcs::KSImpl solver(molecule, config);
  const auto& ctx = solver.run();
  ASSERT_TRUE(ctx.result.converged);
  EXPECT_NEAR(ctx.result.scf_total_energy, -74.873106298,
              testing::scf_energy_tolerance);

  const auto& C = solver.get_orbitals_matrix();
  const auto& P = solver.get_density_matrix();
  const auto& eps = solver.get_eigenvalues();
  const int n_occ = solver.get_num_electrons()[0];
  const auto C_occ = C.leftCols(n_occ);
  const qcs::RowMajorMatrix P_from_C = 2.0 * C_occ * C_occ.transpose();
  EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));

  // Verify the converged GDM orbitals stay in the non-Aufbau minimum
  // (HOMO > LUMO) and match the returned KS energy and Fock matrix.
  EXPECT_GT(eps(0, n_occ - 1), eps(0, n_occ));
  EXPECT_NE(messages.str().find("non-Aufbau"), std::string::npos);

  const auto [orbital_energy, fock_from_C] =
      static_cast<const qcs::SCFImpl&>(solver)
          .evaluate_trial_density_energy_and_fock(P_from_C);
  EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
  EXPECT_TRUE(fock_from_C.isApprox(solver.get_fock_matrix(), 1e-9));
}

TEST_F(ScfTest, PureGdmZeroVirtualPopulatesOrbitalsAndMatchesEnergy) {
  namespace qcs = qdk::chemistry::scf;
  auto he =
      std::make_shared<Structure>(std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
                                  std::vector<std::string>{"He"});
  auto molecule =
      qdk::chemistry::utils::microsoft::convert_to_molecule(*he, 0, 1);

  qcs::SCFConfig config{};
  config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
  config.basis = "sto-3g";
  config.scf_algorithm.method = qcs::SCFAlgorithmName::GDM;
  config.scf_algorithm.max_iteration = 50;
  config.density_init_method = qcs::DensityInitializationMethod::Atom;
  config.scf_orbital_type = qcs::SCFOrbitalType::Restricted;
  config.exc.xc_name = "hf";
  config.eri.method = qcs::ERIMethod::Libint2Direct;
  config.k_eri = config.eri;
  config.grad_eri = config.eri;

  qcs::SCFImpl solver(molecule, config);
  const auto& ctx = solver.run();
  ASSERT_TRUE(ctx.result.converged);

  const auto& C = solver.get_orbitals_matrix();
  const auto& S = solver.overlap();
  const auto& P = solver.get_density_matrix();
  const auto& eps = solver.get_eigenvalues();
  const qcs::RowMajorMatrix P_from_C = 2.0 * C * C.transpose();
  EXPECT_FALSE(C.isZero());
  EXPECT_TRUE((C.transpose() * S * C)
                  .isApprox(qcs::RowMajorMatrix::Identity(1, 1), 1e-12));
  EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));
  EXPECT_TRUE(eps.allFinite());
  EXPECT_LT(eps(0, 0), 0.0);

  const double orbital_energy =
      solver.evaluate_trial_density_energy_and_fock(P_from_C).first;
  EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
}

TEST_F(ScfTest, PureGdmWithVirtualOrbitalsConvergesAndMatchesEnergy) {
  namespace qcs = qdk::chemistry::scf;
  auto water = testing::create_water_structure();
  auto oh = testing::create_oh_structure();
  auto hydrogen =
      std::make_shared<Structure>(std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
                                  std::vector<std::string>{"H"});

  struct Case {
    const char* label;
    std::shared_ptr<Structure> structure;
    int multiplicity;
    const char* basis;
    qcs::SCFOrbitalType orbital_type;
    qcs::DensityInitializationMethod init_method;
    double reference_energy;
  };

  const std::vector<Case> cases = {
      {"rhf_atom", water, 1, "cc-pvdz", qcs::SCFOrbitalType::Restricted,
       qcs::DensityInitializationMethod::Atom, -75.98979578716},
      {"rhf_core", water, 1, "cc-pvdz", qcs::SCFOrbitalType::Restricted,
       qcs::DensityInitializationMethod::Core, -75.98979578716},
      {"rohf_atom", oh, 2, "cc-pvdz", qcs::SCFOrbitalType::RestrictedOpenShell,
       qcs::DensityInitializationMethod::Atom, -75.390010389227},
      {"rohf_core", oh, 2, "cc-pvdz", qcs::SCFOrbitalType::RestrictedOpenShell,
       qcs::DensityInitializationMethod::Core, -75.390010389227},
      {"uhf_atom", oh, 2, "cc-pvdz", qcs::SCFOrbitalType::Unrestricted,
       qcs::DensityInitializationMethod::Atom, -75.393846033459},
      {"uhf_core", oh, 2, "cc-pvdz", qcs::SCFOrbitalType::Unrestricted,
       qcs::DensityInitializationMethod::Core, -75.393846033459},
      {"h_uhf_core_ccpvdz", hydrogen, 2, "cc-pvdz",
       qcs::SCFOrbitalType::Unrestricted,
       qcs::DensityInitializationMethod::Core, -0.49927840},
  };

  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.label);
    auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
        *test_case.structure, 0, test_case.multiplicity);

    qcs::SCFConfig config{};
    config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
    config.basis = test_case.basis;
    config.scf_algorithm.method = qcs::SCFAlgorithmName::GDM;
    config.scf_algorithm.max_iteration = 100;
    config.scf_algorithm.og_threshold = 1e-7;
    config.scf_algorithm.density_threshold = 1e-5;
    config.density_init_method = test_case.init_method;
    config.scf_orbital_type = test_case.orbital_type;
    config.exc.xc_name = "hf";
    config.eri.method = qcs::ERIMethod::Libint2Direct;
    config.k_eri = config.eri;
    config.grad_eri = config.eri;

    qcs::SCFImpl solver(molecule, config);
    const auto& ctx = solver.run();
    ASSERT_TRUE(ctx.result.converged);
    EXPECT_NEAR(ctx.result.scf_total_energy, test_case.reference_energy,
                testing::scf_energy_tolerance);

    const auto& C = solver.get_orbitals_matrix();
    const auto& P = solver.get_density_matrix();
    const auto& eps = solver.get_eigenvalues();
    EXPECT_FALSE(C.isZero());
    EXPECT_TRUE(eps.allFinite());

    const int nao = solver.get_num_atomic_orbitals();
    const auto nelec = solver.get_num_electrons();
    qcs::RowMajorMatrix P_from_C(P.rows(), P.cols());
    if (test_case.orbital_type == qcs::SCFOrbitalType::Restricted) {
      const auto C_occ = C.leftCols(nelec[0]);
      P_from_C = 2.0 * C_occ * C_occ.transpose();
    } else if (test_case.orbital_type ==
               qcs::SCFOrbitalType::RestrictedOpenShell) {
      const auto C_a = C.leftCols(nelec[0]);
      const auto C_b = C.leftCols(nelec[1]);
      P_from_C.topRows(nao) = C_a * C_a.transpose();
      P_from_C.bottomRows(nao) = C_b * C_b.transpose();
    } else {
      const auto C_a = C.topRows(nao).leftCols(nelec[0]);
      const auto C_b = C.bottomRows(nao).leftCols(nelec[1]);
      P_from_C.topRows(nao) = C_a * C_a.transpose();
      P_from_C.bottomRows(nao) = C_b * C_b.transpose();
    }
    EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));

    const auto [orbital_energy, fock_from_C] =
        solver.evaluate_trial_density_energy_and_fock(P_from_C);
    EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
    EXPECT_TRUE(fock_from_C.isApprox(solver.get_fock_matrix(), 1e-9));
  }
}

TEST_F(ScfTest, PureGdmOpenShellZeroVirtualCoreGuessMatchesEnergy) {
  namespace qcs = qdk::chemistry::scf;
  auto hydrogen =
      std::make_shared<Structure>(std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
                                  std::vector<std::string>{"H"});
  auto molecule =
      qdk::chemistry::utils::microsoft::convert_to_molecule(*hydrogen, 0, 2);

  qcs::SCFConfig config{};
  config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
  config.basis = "sto-3g";
  config.scf_algorithm.method = qcs::SCFAlgorithmName::GDM;
  config.scf_algorithm.max_iteration = 50;
  config.density_init_method = qcs::DensityInitializationMethod::Core;
  config.scf_orbital_type = qcs::SCFOrbitalType::Unrestricted;
  config.exc.xc_name = "hf";
  config.eri.method = qcs::ERIMethod::Libint2Direct;
  config.k_eri = config.eri;
  config.grad_eri = config.eri;

  qcs::SCFImpl solver(molecule, config);
  const auto& ctx = solver.run();
  ASSERT_TRUE(ctx.result.converged);
  EXPECT_NEAR(ctx.result.scf_total_energy, -0.46658185,
              testing::scf_energy_tolerance);

  const auto& C = solver.get_orbitals_matrix();
  const auto& P = solver.get_density_matrix();
  const auto& eps = solver.get_eigenvalues();
  const int nao = solver.get_num_atomic_orbitals();
  const auto nelec = solver.get_num_electrons();
  ASSERT_EQ(nelec[0], 1);
  ASSERT_EQ(nelec[1], 0);
  EXPECT_FALSE(C.isZero());
  EXPECT_TRUE(eps.allFinite());

  qcs::RowMajorMatrix P_from_C(P.rows(), P.cols());
  const auto C_a = C.topRows(nao).leftCols(nelec[0]);
  P_from_C.topRows(nao) = C_a * C_a.transpose();
  P_from_C.bottomRows(nao).setZero();
  EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));
  EXPECT_TRUE(P.bottomRows(nao).isZero(1e-12));

  const auto [orbital_energy, fock_from_C] =
      solver.evaluate_trial_density_energy_and_fock(P_from_C);
  EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
  EXPECT_TRUE(fock_from_C.isApprox(solver.get_fock_matrix(), 1e-9));
}

TEST_F(ScfTest, DampedDiisGdmReconstructsUndampedDensityAtHandoff) {
  namespace qcs = qdk::chemistry::scf;
  using qdk::chemistry::utils::Logger;
  using qdk::chemistry::utils::LogLevel;

  auto water = testing::create_water_structure();
  auto oh = testing::create_oh_structure();
  auto h2_cation = std::make_shared<Structure>(
      std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}},
      std::vector<std::string>{"H", "H"});

  struct Case {
    const char* label;
    std::shared_ptr<Structure> structure;
    int charge;
    int multiplicity;
    qcs::SCFOrbitalType orbital_type;
    double reference_energy;
  };

  const std::vector<Case> cases = {
      {"rhf", water, 0, 1, qcs::SCFOrbitalType::Restricted, -75.98979578716},
      {"rohf", oh, 0, 2, qcs::SCFOrbitalType::RestrictedOpenShell,
       -75.390010389227},
      {"uhf", oh, 0, 2, qcs::SCFOrbitalType::Unrestricted, -75.393846033459},
      {"h2_cation_uhf", h2_cation, 1, 2, qcs::SCFOrbitalType::Unrestricted,
       -0.600264666688},
  };

  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.label);
    std::ostringstream messages;
    auto logger = Logger::get();
    LoggerGuard guard{logger, logger->sinks(), Logger::get_global_level()};
    logger->sinks().push_back(
        std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
    Logger::set_global_level(LogLevel::info);

    auto molecule = qdk::chemistry::utils::microsoft::convert_to_molecule(
        *test_case.structure, test_case.charge, test_case.multiplicity);

    qcs::SCFConfig config{};
    config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
    config.basis = "cc-pvdz";
    config.scf_algorithm.method = qcs::SCFAlgorithmName::DIIS_GDM;
    config.scf_algorithm.max_iteration = 100;
    config.scf_algorithm.og_threshold = 1e-7;
    config.scf_algorithm.density_threshold = 1e-5;
    config.scf_algorithm.enable_damping = true;
    config.scf_algorithm.damping_factor = 0.75;
    config.scf_algorithm.damping_threshold = 0.0;
    config.scf_algorithm.gdm_config.gdm_max_diis_iteration = 2;
    config.scf_algorithm.gdm_config.energy_thresh_diis_switch = 1.0;
    config.density_init_method = qcs::DensityInitializationMethod::Atom;
    config.scf_orbital_type = test_case.orbital_type;
    config.exc.xc_name = "hf";
    config.eri.method = qcs::ERIMethod::Libint2Direct;
    config.k_eri = config.eri;
    config.grad_eri = config.eri;

    qcs::SCFImpl solver(molecule, config);
    const auto& ctx = solver.run();
    ASSERT_TRUE(ctx.result.converged);
    EXPECT_NEAR(ctx.result.scf_total_energy, test_case.reference_energy,
                testing::scf_energy_tolerance);

    const std::string log_text = messages.str();
    const auto undamp_pos =
        log_text.find("Reconstructing undamped density before switching");
    const auto switch_pos = log_text.find("Switching from DIIS to GDM");
    EXPECT_NE(undamp_pos, std::string::npos);
    EXPECT_NE(switch_pos, std::string::npos);
    if (undamp_pos != std::string::npos && switch_pos != std::string::npos) {
      EXPECT_LT(undamp_pos, switch_pos);
    }

    const auto& C = solver.get_orbitals_matrix();
    const auto& P = solver.get_density_matrix();
    const int nao = solver.get_num_atomic_orbitals();
    const auto nelec = solver.get_num_electrons();
    qcs::RowMajorMatrix P_from_C(P.rows(), P.cols());
    if (test_case.orbital_type == qcs::SCFOrbitalType::Restricted) {
      const auto C_occ = C.leftCols(nelec[0]);
      P_from_C = 2.0 * C_occ * C_occ.transpose();
    } else if (test_case.orbital_type ==
               qcs::SCFOrbitalType::RestrictedOpenShell) {
      const auto C_a = C.leftCols(nelec[0]);
      const auto C_b = C.leftCols(nelec[1]);
      P_from_C.topRows(nao) = C_a * C_a.transpose();
      P_from_C.bottomRows(nao) = C_b * C_b.transpose();
    } else {
      const auto C_a = C.topRows(nao).leftCols(nelec[0]);
      const auto C_b = C.bottomRows(nao).leftCols(nelec[1]);
      P_from_C.topRows(nao) = C_a * C_a.transpose();
      P_from_C.bottomRows(nao) = C_b * C_b.transpose();
    }
    EXPECT_TRUE(P_from_C.isApprox(P, 1e-12));

    const auto [orbital_energy, fock_from_C] =
        solver.evaluate_trial_density_energy_and_fock(P_from_C);
    EXPECT_NEAR(ctx.result.scf_total_energy, orbital_energy, 1e-9);
    EXPECT_TRUE(fock_from_C.isApprox(solver.get_fock_matrix(), 1e-9));
  }
}

TEST_F(ScfTest, UserProvidedWithoutDensityThrows) {
  namespace qcs = qdk::chemistry::scf;
  auto he =
      std::make_shared<Structure>(std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
                                  std::vector<std::string>{"He"});
  auto molecule =
      qdk::chemistry::utils::microsoft::convert_to_molecule(*he, 0, 1);

  qcs::SCFConfig config{};
  config.mpi = qcs::ParallelConfig{1, 0, 1, 0};
  config.basis = "sto-3g";
  config.density_init_method = qcs::DensityInitializationMethod::UserProvided;
  config.scf_orbital_type = qcs::SCFOrbitalType::Restricted;
  config.exc.xc_name = "hf";
  config.eri.method = qcs::ERIMethod::Incore;
  config.k_eri = config.eri;
  config.grad_eri = config.eri;

  qcs::SCFImpl solver(molecule, config);
  try {
    solver.run();
    FAIL() << "Expected std::runtime_error when UserProvided density is unset";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("requires an input density matrix"),
              std::string::npos)
        << "Unexpected error message: " << e.what();
  }
}
