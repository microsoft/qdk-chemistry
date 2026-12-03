// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "scf.hpp"

#include <qdk/chemistry/scf/core/eri.h>
#include <qdk/chemistry/scf/core/molecule.h>
#include <qdk/chemistry/scf/core/scf.h>
#include <qdk/chemistry/scf/scf/scf_solver.h>
#include <qdk/chemistry/scf/util/gauxc_registry.h>
#include <qdk/chemistry/scf/util/libint2_util.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <qdk/chemistry/algorithms/jk_builder.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Local implementation details
#include "utils.hpp"

namespace qdk::chemistry::algorithms::microsoft {

namespace qcs = qdk::chemistry::scf;
using qcs::SCFOrbitalType;

// Bring logger types into scope
using qdk::chemistry::utils::Logger;
using qdk::chemistry::utils::LogLevel;

ScfSettings::ScfSettings()
    : qdk::chemistry::algorithms::ElectronicStructureSettings() {
  set_default("level_shift", -1.0);
  set_default("enable_gdm", true);
  set_default("energy_thresh_diis_switch", 1e-3);
  set_default("gdm_max_diis_iteration", 50);
  set_default("gdm_bfgs_history_size_limit", 50);
  set_default("fock_reset_steps", 1073741824);
  set_default("eri_threshold", -1.0);
  set_default("jk_builder", data::AlgorithmRef("jk_builder", "qdk"),
              "J/K builder for the Coulomb and exchange matrices");
  set_default("jk_gradient_builder",
              data::AlgorithmRef("jk_gradient_builder", "qdk"),
              "J/K gradient builder for the nuclear gradients of the Coulomb "
              "and exchange energies");
  // Settings of earlier releases, forwarded to the J/K builders
  set_default("eri_method", std::string("direct"),
              "Deprecated: set eri_method in the jk_builder",
              data::ListConstraint<std::string>{
                  {std::vector<std::string>{"direct", "incore"}}},
              false);
  set_default("eri_use_atomics", data::SettingValue{false},
              "Deprecated: set eri_use_atomics in the jk_builder", std::nullopt,
              false);
  set_default("shell_pair_threshold", 1e-12,
              "Deprecated: set shell_pair_threshold in the jk_builder and "
              "jk_gradient_builder",
              std::nullopt, false);
  set_default("relativity", std::string(""),
              "Relativistic treatment: '' for nonrelativistic, "
              "'sf-x2c' for spin-free X2C with basis decontraction and "
              "recontraction, or 'sf-x2c-contracted' for spin-free X2C in "
              "the supplied contracted basis. Both X2C options use "
              "the one-electron approximation",
              data::ListConstraint<std::string>{
                  {utils::microsoft::relativity_labels()}});
  set_default("nthreads", static_cast<int64_t>(-1),
              "Number of OpenMP threads to use for SCF calculation. "
              "Set to -1 to use all available threads.");
}

// Helper function to calculate alpha and beta electron counts
std::pair<int, int> calculate_electron_counts(
    int total_effective_nuclear_charge, int charge, int multiplicity) {
  QDK_LOG_TRACE_ENTERING();
  int total_electrons = total_effective_nuclear_charge - charge;
  int n_alpha = (total_electrons + multiplicity - 1) / 2;
  int n_beta = total_electrons - n_alpha;
  return {n_alpha, n_beta};
}

/// ERI engine of the SCF building J, K, and their gradients with nested J/K
/// builders, J with the Coulomb kernel and K with the kernels of the exchange
/// operator v = alpha / r + beta erfc(omega r) / r
class JKBuilderERI : public qcs::ERI {
 public:
  /**
   * @brief Construct the engine of the SCF from its J/K builders
   *
   * @param qdk_basis_set Basis set of the SCF
   * @param jk_builder Builder of J and K
   * @param jk_gradient_builder Builder of the gradients of E_J and E_K
   * @param basis_set Basis set of the SCF in the internal format
   * @param cfg Configuration of the SCF
   */
  JKBuilderERI(
      std::shared_ptr<data::BasisSet> qdk_basis_set,
      std::shared_ptr<algorithms::JKBuilder> jk_builder,
      std::shared_ptr<algorithms::JKGradientBuilder> jk_gradient_builder,
      qcs::BasisSet& basis_set, const qcs::SCFConfig& cfg)
      : ERI(cfg.scf_orbital_type, cfg.eri.eri_threshold, basis_set, cfg.mpi),
        _qdk_basis_set(std::move(qdk_basis_set)),
        _jk_builder(std::move(jk_builder)),
        _jk_gradient_builder(std::move(jk_gradient_builder)),
        _coulomb(std::make_shared<const data::CoulombKernel>()) {}

  /**
   * @brief Build J and K of the SCF's density matrices with the J/K builder
   *
   * The builders return complete matrices, so the MPI reduction of
   * ERI::build_JK is skipped.
   *
   * @param P Density matrices of the SCF
   * @param J Coulomb matrices, overwritten unless null
   * @param K Exchange matrices, overwritten unless null
   * @param alpha Coefficient of the full-range exchange operator
   * @param beta Coefficient of the short-range exchange operator
   * @param omega Range-separation parameter
   */
  void build_JK(const double* P, double* J, double* K, double alpha,
                double beta, double omega) override {
    build_JK_impl_(P, J, K, alpha, beta, omega);
  }

  /**
   * @brief Build the gradients of E_J and E_K with the J/K gradient builder
   *
   * @param P Density matrices of the SCF
   * @param dJ Gradient of E_J, 3 x atoms row-major, overwritten unless null
   * @param dK Gradient of E_K, as dJ
   * @param alpha Coefficient of the full-range exchange operator
   * @param beta Coefficient of the short-range exchange operator
   * @param omega Range-separation parameter
   */
  void get_gradients(const double* P, double* dJ, double* dK, double alpha,
                     double beta, double omega) override {
    run_builder(*_jk_gradient_builder, spin_densities(P, true), dJ, dK,
                3 * basis_set_.mol->n_atoms, alpha, beta, omega,
                [this](const auto& gradients, double* d, double scale) {
                  add_gradients(gradients, d, scale);
                });
  }

 protected:
  /// @copydoc build_JK
  void build_JK_impl_(const double* P, double* J, double* K, double alpha,
                      double beta, double omega) override {
    const size_t n = basis_set_.num_atomic_orbitals;
    run_builder(*_jk_builder, spin_densities(P, false), J, K,
                (has_spin_split_density() ? 2 : 1) * n * n, alpha, beta, omega,
                [this](const auto& X, double* Y, double scale) {
                  add_spin_blocks(X, Y, scale);
                });
  }

  /// @brief Not provided by J/K builders @throws std::runtime_error Always
  void quarter_trans_impl(size_t, const double*, double*) override {
    throw std::runtime_error(
        "J/K builders do not provide quarter transformations");
  }

 private:
  /**
   * @brief Run a builder for J with the Coulomb kernel and K with the fewest
   * kernels of the exchange operator, J along with the first kernel
   *
   * @param builder J/K builder or J/K gradient builder
   * @param densities Density matrices of the SCF
   * @param J Coulomb result, overwritten unless null
   * @param K Exchange result, overwritten unless null
   * @param size Size of J and K
   * @param alpha Coefficient of the full-range exchange operator
   * @param beta Coefficient of the short-range exchange operator
   * @param omega Range-separation parameter
   * @param add Adds a scaled builder result to J or K
   */
  template <class Builder, class Add>
  void run_builder(
      Builder& builder,
      const std::shared_ptr<const data::SymmetryBlockedTensor<2>>& densities,
      double* J, double* K, size_t size, double alpha, double beta,
      double omega, const Add& add) const {
    // v = alpha / r + beta erfc(omega r) / r as coefficients and kernels
    std::vector<std::pair<double, std::shared_ptr<const data::TwoBodyKernel>>>
        terms;
    const bool range_separated =
        std::abs(beta) > 1e-12 && std::abs(omega) > 1e-12;
    if (K && range_separated && alpha == 0.0) {
      terms.emplace_back(
          beta, std::make_shared<const data::ErfcCoulombKernel>(omega));
    } else if (K) {
      if (alpha + beta != 0.0) terms.emplace_back(alpha + beta, _coulomb);
      if (range_separated) {
        terms.emplace_back(
            -beta, std::make_shared<const data::ErfCoulombKernel>(omega));
      }
    }
    if (J) std::fill_n(J, size, 0.0);
    if (K) std::fill_n(K, size, 0.0);
    for (size_t i = 0; i < std::max<size_t>(terms.size(), J ? 1 : 0); ++i) {
      const auto j_kernel = i == 0 && J ? _coulomb : nullptr;
      const auto k_kernel = i < terms.size() ? terms[i].second : nullptr;
      auto [coulomb, exchange] =
          builder.run(_qdk_basis_set, j_kernel, k_kernel, densities);
      if (j_kernel) add(coulomb, J, 1.0);
      if (k_kernel) add(exchange, K, terms[i].first);
    }
  }

  /**
   * @brief The SCF's density matrices as a spin-diagonal tensor
   *
   * The SCF's single density matrix is passed to builds unscaled, since it
   * expects J and K of that matrix, and to gradients halved, since there it is
   * the total density.
   *
   * @param P Density matrices of the SCF
   * @param total Whether a single density matrix is the total density
   * @return The density matrices of the spin blocks
   */
  std::shared_ptr<const data::SymmetryBlockedTensor<2>> spin_densities(
      const double* P, bool total) const {
    const size_t n = basis_set_.num_atomic_orbitals;
    const bool restricted = !has_spin_split_density();
    const double scale = restricted && total ? 0.5 : 1.0;
    const Eigen::Map<const Eigen::MatrixXd> P_alpha(P, n, n);
    const Eigen::Map<const Eigen::MatrixXd> P_beta(restricted ? P : P + n * n,
                                                   n, n);
    return std::make_shared<const data::SymmetryBlockedTensor<2>>(
        data::make_spin_diagonal_rank2_sbt(scale * P_alpha, scale * P_beta,
                                           restricted));
  }

  /**
   * @brief Add the scaled spin blocks of a builder result to an SCF buffer
   *
   * @param X Builder result
   * @param Y SCF buffer
   * @param scale Scale of X
   * @throws std::runtime_error If X has no n x n spin blocks
   */
  void add_spin_blocks(
      const std::shared_ptr<const data::SymmetryBlockedTensor<2>>& X, double* Y,
      double scale) const {
    const size_t n = basis_set_.num_atomic_orbitals;
    for (size_t s = 0; s < (has_spin_split_density() ? 2u : 1u); ++s) {
      const auto spin = s == 0 ? data::axes::alpha() : data::axes::beta();
      const auto* block =
          X && X->has_block({spin, spin}) ? &X->block({spin, spin}) : nullptr;
      if (!block || static_cast<size_t>(block->rows()) != n ||
          static_cast<size_t>(block->cols()) != n) {
        throw std::runtime_error("J/K builder '" + _jk_builder->name() +
                                 "' returned no " + std::to_string(n) + " x " +
                                 std::to_string(n) + " spin blocks");
      }
      Eigen::Map<Eigen::MatrixXd>(Y + s * n * n, n, n) += scale * *block;
    }
  }

  /**
   * @brief Add a scaled gradient builder result to an SCF buffer
   *
   * @param gradients Builder result
   * @param d SCF buffer, 3 x atoms row-major
   * @param scale Scale of gradients
   * @throws std::runtime_error If gradients is not of every atom
   */
  void add_gradients(const std::shared_ptr<data::NuclearGradients>& gradients,
                     double* d, double scale) const {
    const size_t num_atoms = basis_set_.mol->n_atoms;
    if (!gradients ||
        static_cast<size_t>(gradients->get_values().size()) != 3 * num_atoms) {
      throw std::runtime_error(
          "J/K gradient builder '" + _jk_gradient_builder->name() +
          "' returned no gradients of " + std::to_string(num_atoms) + " atoms");
    }
    using Gradient = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<Gradient>(d, 3, num_atoms) +=
        scale * Eigen::Map<const Eigen::Matrix3Xd>(
                    gradients->get_values().data(), 3, num_atoms);
  }

  std::shared_ptr<data::BasisSet> _qdk_basis_set;
  std::shared_ptr<algorithms::JKBuilder> _jk_builder;
  std::shared_ptr<algorithms::JKGradientBuilder> _jk_gradient_builder;
  std::shared_ptr<const data::TwoBodyKernel> _coulomb;
};

ScfCalculationResult ScfSolver::_run_with_options(
    std::shared_ptr<data::Structure> structure, int charge, int multiplicity,
    BasisOrGuessType basis_or_guess, bool require_gradient) const {
  QDK_LOG_TRACE_ENTERING();
  // Initialize the backend if not already done
  utils::microsoft::initialize_backend();

  // check basis_or_guess type
  if (basis_or_guess.valueless_by_exception()) {
    throw std::invalid_argument(
        "basis_or_guess is valueless due to an exception.");
  }
  enum class BasisSetType { Explicit, FromString, FromOrbitals };
  BasisSetType basis_set_type;

  std::string basis_set_name;
  std::shared_ptr<data::BasisSet> qdk_raw_basis_set = nullptr;
  if (std::holds_alternative<std::shared_ptr<data::Orbitals>>(basis_or_guess)) {
    auto orbitals = std::get<std::shared_ptr<data::Orbitals>>(basis_or_guess);
    if (!orbitals || !orbitals->get_basis_set()) {
      throw std::invalid_argument(
          "Orbitals initial guess must include a basis set.");
    }
    basis_set_type = BasisSetType::FromOrbitals;
    basis_set_name = orbitals->get_basis_set()->get_name();
    std::transform(
        basis_set_name.begin(), basis_set_name.end(), basis_set_name.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    qdk_raw_basis_set = orbitals->get_basis_set();
  } else if (std::holds_alternative<std::shared_ptr<data::BasisSet>>(
                 basis_or_guess)) {
    auto basis = std::get<std::shared_ptr<data::BasisSet>>(basis_or_guess);
    if (!basis) {
      throw std::invalid_argument(
          "Explicit BasisSet argument must not be null.");
    }
    basis_set_type = BasisSetType::Explicit;
    basis_set_name = basis->get_name();
    std::transform(
        basis_set_name.begin(), basis_set_name.end(), basis_set_name.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    qdk_raw_basis_set = basis;
  } else if (std::holds_alternative<std::string>(basis_or_guess)) {
    basis_set_type = BasisSetType::FromString;
    basis_set_name = std::get<std::string>(basis_or_guess);
    std::transform(
        basis_set_name.begin(), basis_set_name.end(), basis_set_name.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (basis_set_name == data::BasisSet::custom_name) {
      throw std::invalid_argument(
          "Custom basis name requires an explicit BasisSet or Orbitals.");
    }
    qdk_raw_basis_set =
        data::BasisSet::from_basis_name(basis_set_name, structure);
  } else {
    throw std::logic_error("Unhandled basis_or_guess alternative.");
  }

  const auto basis_structure = qdk_raw_basis_set->get_structure();
  if (basis_structure->get_atomic_symbols() !=
      structure->get_atomic_symbols()) {
    throw std::invalid_argument(
        "SCF basis and structure must have the same atom ordering and "
        "elements");
  }
  if (basis_set_type == BasisSetType::FromOrbitals &&
      (basis_structure->get_coordinates() - structure->get_coordinates())
              .cwiseAbs()
              .maxCoeff() > 1e-12) {
    // Orbital restarts follow the atoms; the input orbitals are not modified.
    if (qdk_raw_basis_set->has_ecp_shells() ||
        qdk_raw_basis_set->has_ecp_electrons()) {
      qdk_raw_basis_set = std::make_shared<data::BasisSet>(
          qdk_raw_basis_set->get_name(), qdk_raw_basis_set->get_shells(),
          qdk_raw_basis_set->get_ecp_name(),
          qdk_raw_basis_set->get_ecp_shells(),
          qdk_raw_basis_set->get_ecp_electrons(), structure,
          qdk_raw_basis_set->get_atomic_orbital_type());
    } else {
      qdk_raw_basis_set = std::make_shared<data::BasisSet>(
          qdk_raw_basis_set->get_name(), qdk_raw_basis_set->get_shells(),
          structure, qdk_raw_basis_set->ao_symmetries(),
          qdk_raw_basis_set->ao_extents(),
          qdk_raw_basis_set->get_atomic_orbital_type());
    }
  }

  // Extract geometry from structure object
  std::vector<double> geometry(3 * structure->get_num_atoms());
  std::vector<std::string> symbols(structure->get_num_atoms());
  for (unsigned i = 0; i < structure->get_num_atoms(); ++i) {
    Eigen::Vector3d coords = structure->get_atom_coordinates(i);
    geometry[3 * i] = coords.x();
    geometry[3 * i + 1] = coords.y();
    geometry[3 * i + 2] = coords.z();
    symbols[i] = structure->get_atom_symbol(i);
  }

  const auto effective_nuclear_charges =
      utils::microsoft::to_integral_nuclear_charges(
          qdk_raw_basis_set->get_effective_nuclear_charges());
  const int total_effective_nuclear_charge = static_cast<int>(
      std::accumulate(effective_nuclear_charges.begin(),
                      effective_nuclear_charges.end(), std::uint64_t{0}));

  // Determine the multiplicity
  if (multiplicity < 0) {
    // Default to singlet for closed shell, doublet for open-shell
    multiplicity = ((total_effective_nuclear_charge - charge) % 2 == 0) ? 1 : 2;
    QDK_LOGGER().warn("No multiplicity specified. Defaulting to {} ({}).",
                      multiplicity, multiplicity == 1 ? "singlet" : "doublet");
  }

  const bool open_shell = (multiplicity != 1);

  // Determine reference type and unrestricted flag
  std::string scf_type = _settings->get<std::string>("scf_type");
  std::transform(scf_type.begin(), scf_type.end(), scf_type.begin(), ::tolower);

  auto scf_orbital_type = SCFOrbitalType::Restricted;
  if (scf_type == "auto") {
    scf_orbital_type =
        open_shell ? SCFOrbitalType::Unrestricted : SCFOrbitalType::Restricted;
  } else if (scf_type == "unrestricted") {
    scf_orbital_type = SCFOrbitalType::Unrestricted;
    if (!open_shell && basis_set_type != BasisSetType::FromOrbitals) {
      QDK_LOGGER().warn(
          "Unrestricted reference requested for closed-shell system. "
          "Automatic spin symmetry breaking is not supported. "
          "Consider providing a spin-broken initial guess if desired.");
    }
  } else if (scf_type == "restricted") {
    scf_orbital_type = open_shell ? SCFOrbitalType::RestrictedOpenShell
                                  : SCFOrbitalType::Restricted;
    if (scf_orbital_type == SCFOrbitalType::RestrictedOpenShell) {
      QDK_LOGGER().info(
          "Restricted open-shell request detected; enabling ROHF workflow.");
    }
  } else {
    throw std::invalid_argument(
        "scf_type must be one of: auto, restricted, unrestricted");
  }

  // Extract SCF settings
  std::string method = _settings->get<std::string>("method");
  std::transform(method.begin(), method.end(), method.begin(), ::tolower);
  if (scf_orbital_type == SCFOrbitalType::RestrictedOpenShell &&
      method != "hf") {
    throw std::invalid_argument(
        "Restricted open-shell calculations are only supported for "
        "Hartree-Fock.");
  }

  double convergence_threshold =
      _settings->get<double>("convergence_threshold");
  int64_t max_iterations = _settings->get<int64_t>("max_iterations");
  const qcs::Relativity relativity = utils::microsoft::parse_relativity(
      _settings->get<std::string>("relativity"));

  if (relativity != qcs::Relativity::None &&
      qdk_raw_basis_set->get_atomic_orbital_type() == data::AOType::Cartesian) {
    throw std::invalid_argument(
        "Spin-free X2C currently supports spherical AOs only");
  }

  // Set different convergence threshold according to tolerance
  double orbital_gradient_threshold = convergence_threshold;
  // when convergence_threshold = 1e-7, density_threshold = 1e-5
  double density_threshold = convergence_threshold * 1e2;

  // Create Molecule object
  auto ms_mol = qdk::chemistry::utils::microsoft::convert_to_molecule(
      *structure, charge, multiplicity);
  for (size_t i = 0; i < ms_mol->n_atoms; ++i) {
    ms_mol->atomic_charges[i] = effective_nuclear_charges[i];
  }

  // Create SCFConfig
  auto ms_scf_config = std::make_unique<qcs::SCFConfig>();
  ms_scf_config->mpi = qcs::mpi_default_input();
  ms_scf_config->require_gradient = require_gradient;
  ms_scf_config->require_polarizability = false;
  ms_scf_config->exc.xc_name = method;
  std::transform(ms_scf_config->exc.xc_name.begin(),
                 ms_scf_config->exc.xc_name.end(),
                 ms_scf_config->exc.xc_name.begin(), ::toupper);
  ms_scf_config->basis = basis_set_name;
  ms_scf_config->basis_mode = qcs::BasisMode::PSI4;
  ms_scf_config->scf_orbital_type = scf_orbital_type;
  ms_scf_config->relativity = relativity;
  ms_scf_config->scf_algorithm.density_threshold = density_threshold;
  ms_scf_config->scf_algorithm.og_threshold = orbital_gradient_threshold;
  ms_scf_config->scf_algorithm.max_iteration = max_iterations;
  // Set density initialization method based on whether initial guess is
  // provided
  ms_scf_config->density_init_method =
      basis_set_type == BasisSetType::FromOrbitals
          ? qcs::DensityInitializationMethod::UserProvided
          : qcs::DensityInitializationMethod::Atom;

  double eri_threshold = _settings->get<double>("eri_threshold");
  if (eri_threshold > 0.0) {
    ms_scf_config->eri.eri_threshold = eri_threshold;
  } else {
    // use the appropriate default according to convergence threshold
    double eri_threshold_multiplier = 1.0e-5;
    ms_scf_config->eri.eri_threshold =
        convergence_threshold * eri_threshold_multiplier;
  }
  ms_scf_config->k_eri = ms_scf_config->eri;
  ms_scf_config->grad_eri = ms_scf_config->eri;
  // Deprecated settings that differ from their defaults
  std::vector<std::string> deprecated_settings;
  if (_settings->get<std::string>("eri_method") != "direct") {
    deprecated_settings.push_back("eri_method");
  }
  if (_settings->get<bool>("eri_use_atomics")) {
    deprecated_settings.push_back("eri_use_atomics");
  }
  if (_settings->get<double>("shell_pair_threshold") != 1e-12) {
    deprecated_settings.push_back("shell_pair_threshold");
  }
  for (const auto& key : deprecated_settings) {
    QDK_LOGGER().warn(
        "The '{}' setting of the qdk SCF solver is deprecated and will be "
        "removed in a future release; set it in the jk_builder or "
        "jk_gradient_builder AlgorithmRef instead",
        key);
  }
  ms_scf_config->eri_factory = [this, qdk_raw_basis_set, deprecated_settings](
                                   qcs::BasisSet& basis_set,
                                   const qcs::SCFConfig& cfg) {
    auto jk_builder = _create_nested<JKBuilderFactory>("jk_builder");
    auto jk_gradient_builder =
        _create_nested<JKGradientBuilderFactory>("jk_gradient_builder");
    for (auto* settings :
         {&jk_builder->settings(), &jk_gradient_builder->settings()}) {
      settings->set("eri_threshold", cfg.eri.eri_threshold);
      for (const auto& key : deprecated_settings) {
        if (settings->has(key)) settings->set(key, _settings->get(key));
      }
    }
    return std::make_shared<JKBuilderERI>(
        qdk_raw_basis_set, std::move(jk_builder),
        std::move(jk_gradient_builder), basis_set, cfg);
  };

  ms_scf_config->fock_reset_steps = _settings->get<int64_t>("fock_reset_steps");

  // Convert enable_gdm boolean to algorithm method enum for backward
  // compatibility
  bool enable_gdm = _settings->get<bool>("enable_gdm");
  if (enable_gdm) {
    ms_scf_config->scf_algorithm.method = qcs::SCFAlgorithmName::DIIS_GDM;
  } else {
    ms_scf_config->scf_algorithm.method = qcs::SCFAlgorithmName::DIIS;
  }

  ms_scf_config->scf_algorithm.level_shift =
      _settings->get<double>("level_shift");
  ms_scf_config->scf_algorithm.max_iteration =
      _settings->get<int64_t>("max_iterations");
  ms_scf_config->scf_algorithm.gdm_config.energy_thresh_diis_switch =
      _settings->get<double>("energy_thresh_diis_switch");
  ms_scf_config->scf_algorithm.gdm_config.gdm_max_diis_iteration =
      _settings->get<int64_t>("gdm_max_diis_iteration");
  ms_scf_config->scf_algorithm.gdm_config.gdm_bfgs_history_size_limit =
      _settings->get<int64_t>("gdm_bfgs_history_size_limit");

  // Configure OpenMP thread count if specified
#ifdef _OPENMP
  auto old_max_threads = omp_get_max_threads();
  int64_t nthreads = _settings->get<int64_t>("nthreads");
  if (nthreads > 0) {
    omp_set_num_threads(static_cast<int>(nthreads));
    QDK_LOGGER().debug("Setting OpenMP threads to {} for SCF calculation.",
                       nthreads);
  }
#endif

  qcs::util::ScopedGAUXCCacheCleanup gauxc_cache_cleanup;

  // Create SCF solver based on method and basis set type
  std::shared_ptr<qcs::SCF> scf;
  if (method == "hf") {
    scf = qcs::SCF::make_hf_solver(
        ms_mol, *ms_scf_config,
        utils::microsoft::convert_basis_set_from_qdk(*qdk_raw_basis_set),
        utils::microsoft::convert_basis_set_from_qdk(*qdk_raw_basis_set,
                                                     false));
  } else {
    scf = qcs::SCF::make_ks_solver(
        ms_mol, *ms_scf_config,
        utils::microsoft::convert_basis_set_from_qdk(*qdk_raw_basis_set),
        utils::microsoft::convert_basis_set_from_qdk(*qdk_raw_basis_set,
                                                     false));
  }

  // Compute map from QDK shells to internal representation
  auto qdk_to_internal_shells = utils::microsoft::compute_shell_map(
      *qdk_raw_basis_set, *scf->context().basis_set_raw);

  // Compute the transformation matrix
  const size_t num_atomic_orbitals =
      qdk_raw_basis_set->get_num_atomic_orbitals();
  auto shells = qdk_raw_basis_set->get_shells();
  Eigen::MatrixXd qdk_raw_basis_map(num_atomic_orbitals, num_atomic_orbitals);
  qdk_raw_basis_map.setZero();

  // Convert internal to libint2 basis
  auto libint_basis =
      qcs::libint2_util::convert_to_libint_basisset(*scf->context().basis_set);
  auto libint_sh2bf = libint_basis.shell2bf();

  for (size_t i = 0, ibf = 0; i < qdk_raw_basis_set->get_num_shells(); ++i) {
    const auto& shell = shells[i];
    const auto sh_sz = shell.get_num_atomic_orbitals();
    size_t jbf = libint_sh2bf[qdk_to_internal_shells[i]];

    qdk_raw_basis_map.block(ibf, jbf, sh_sz, sh_sz) =
        Eigen::MatrixXd::Identity(sh_sz, sh_sz);

    ibf += sh_sz;
  }

  // If initial guess is provided, compute density matrix and
  // create new SCF solver
  if (basis_set_type == BasisSetType::FromOrbitals) {
    auto initial_guess =
        std::get<std::shared_ptr<data::Orbitals>>(basis_or_guess);
    const auto& coeff_alpha = initial_guess->coefficients()->block(
        {data::axes::alpha(), data::axes::alpha()});
    const auto& coeff_beta = initial_guess->coefficients()->block(
        {data::axes::beta(), data::axes::beta()});

    // Calculate number of electrons
    auto [n_alpha, n_beta] = calculate_electron_counts(
        total_effective_nuclear_charge, charge, multiplicity);

    const size_t num_atomic_orbitals = coeff_alpha.rows();

    // Compute density matrix from MO coefficients
    qcs::RowMajorMatrix density_matrix;

    const bool is_unrestricted =
        (ms_scf_config->scf_orbital_type == SCFOrbitalType::Unrestricted);
    const bool is_restricted_open_shell = (ms_scf_config->scf_orbital_type ==
                                           SCFOrbitalType::RestrictedOpenShell);
    if (is_unrestricted || is_restricted_open_shell) {
      if (is_unrestricted && initial_guess->is_restricted())
        QDK_LOGGER().warn(
            "Unrestricted calculation requested but restricted "
            "initial guess provided.");

      // For unrestricted case, stack alpha and beta coefficients and compute
      // density
      const size_t num_molecular_orbitals = coeff_alpha.cols();

      // Transform coefficients
      Eigen::MatrixXd C_alpha_transformed =
          qdk_raw_basis_map.transpose() * coeff_alpha;
      Eigen::MatrixXd C_beta_transformed =
          qdk_raw_basis_map.transpose() * coeff_beta;

      // Initialize density matrix for unrestricted case (2 *
      // num_atomic_orbitals * num_atomic_orbitals)
      density_matrix = qcs::RowMajorMatrix::Zero(2 * num_atomic_orbitals,
                                                 num_atomic_orbitals);

      // Alpha density matrix
      Eigen::Map<qcs::RowMajorMatrix> P_alpha(
          density_matrix.data(), num_atomic_orbitals, num_atomic_orbitals);
      P_alpha.noalias() =
          C_alpha_transformed.block(0, 0, num_atomic_orbitals, n_alpha) *
          C_alpha_transformed.block(0, 0, num_atomic_orbitals, n_alpha)
              .transpose();

      // Beta density matrix
      Eigen::Map<qcs::RowMajorMatrix> P_beta(
          density_matrix.data() + num_atomic_orbitals * num_atomic_orbitals,
          num_atomic_orbitals, num_atomic_orbitals);
      P_beta.noalias() =
          C_beta_transformed.block(0, 0, num_atomic_orbitals, n_beta) *
          C_beta_transformed.block(0, 0, num_atomic_orbitals, n_beta)
              .transpose();
    } else {
      if (initial_guess->is_unrestricted()) {
        throw std::invalid_argument(
            "Restricted calculation requested but unrestricted initial guess "
            "provided.");
      }
      // For restricted case, use alpha coefficients only
      Eigen::MatrixXd C_transformed =
          qdk_raw_basis_map.transpose() * coeff_alpha;

      // Initialize density matrix for restricted case
      // (num_atomic_orbitals * num_atomic_orbitals)
      density_matrix =
          qcs::RowMajorMatrix::Zero(num_atomic_orbitals, num_atomic_orbitals);

      // Density matrix = 2 * C_occ * C_occ^T for restricted case
      density_matrix.noalias() =
          2.0 * C_transformed.block(0, 0, num_atomic_orbitals, n_alpha) *
          C_transformed.block(0, 0, num_atomic_orbitals, n_alpha).transpose();
    }

    // Create new SCF solver with density matrix
    auto initial_guess_scf =
        (method == "hf") ? qcs::SCF::make_hf_solver(
                               ms_mol, *ms_scf_config, density_matrix,
                               utils::microsoft::convert_basis_set_from_qdk(
                                   *qdk_raw_basis_set),
                               utils::microsoft::convert_basis_set_from_qdk(
                                   *qdk_raw_basis_set, false))
                         : qcs::SCF::make_ks_solver(
                               ms_mol, *ms_scf_config, density_matrix,
                               utils::microsoft::convert_basis_set_from_qdk(
                                   *qdk_raw_basis_set),
                               utils::microsoft::convert_basis_set_from_qdk(
                                   *qdk_raw_basis_set, false));

    // Replace the original scf with the initial guess version
    scf = std::move(initial_guess_scf);
  }

  // Run SCF calculation
  auto& context = scf->run();

  // Reset threads
#ifdef _OPENMP
  if (old_max_threads != 1) omp_set_num_threads(old_max_threads);
#endif

  // Handle Return
  if (!context.result.converged) {
    throw std::runtime_error("SCF did not converge");
  }

  // Compute AO overlap
  auto ao_overlap =
      qdk_raw_basis_map * scf->overlap() * qdk_raw_basis_map.transpose();

  // Compute Aufbau occupations
  auto nelec = scf->get_num_electrons();

  std::shared_ptr<data::Orbitals> orbitals;
  const bool is_unrestricted =
      (ms_scf_config->scf_orbital_type == SCFOrbitalType::Unrestricted);
  if (is_unrestricted) {
    // Unrestricted case - store matrices first to avoid
    // temporaries
    const auto& C_full = scf->get_orbitals_matrix();
    const size_t num_atomic_orbitals = C_full.rows() / 2;
    const size_t num_molecular_orbitals = C_full.cols();
    Eigen::MatrixXd C_alpha =
        qdk_raw_basis_map *
        C_full.block(0, 0, num_atomic_orbitals, num_molecular_orbitals);
    Eigen::MatrixXd C_beta =
        qdk_raw_basis_map * C_full.block(num_atomic_orbitals, 0,
                                         num_atomic_orbitals,
                                         num_molecular_orbitals);

    const auto& eps = scf->get_eigenvalues();
    Eigen::VectorXd energies_alpha = eps.row(0);
    Eigen::VectorXd energies_beta = eps.row(1);

    orbitals = std::make_shared<data::Orbitals>(C_alpha, C_beta, energies_alpha,
                                                energies_beta, ao_overlap,
                                                qdk_raw_basis_set);

  } else {
    // Restricted case - store matrices first to avoid
    // temporaries
    Eigen::MatrixXd coefficients =
        qdk_raw_basis_map * scf->get_orbitals_matrix();

    Eigen::VectorXd energies(scf->get_num_molecular_orbitals());
    const auto& eps = scf->get_eigenvalues();
    energies = eps.row(0);

    orbitals = std::make_shared<data::Orbitals>(coefficients, energies,
                                                ao_overlap, qdk_raw_basis_set);
  }

  // Create canonical Hartree-Fock Configuration
  size_t n_orbitals = orbitals->get_num_molecular_orbitals();
  auto hf_det = data::Configuration::canonical_hf_configuration(
      nelec[0], nelec[1], n_orbitals);

  // Create StateVectorContainer
  auto container = std::make_unique<data::StateVectorContainer>(
      hf_det, orbitals, "electrons");

  // Create Wavefunction
  data::Wavefunction wavefunction(std::move(container));

  // Return total energy
  double total_energy = context.result.scf_total_energy;

  std::optional<Eigen::VectorXd> gradient;
  if (require_gradient && ms_scf_config->mpi.world_rank == 0) {
    const auto& raw_gradient = context.result.scf_total_gradient;
    const auto expected_size = 3 * structure->get_num_atoms();
    if (raw_gradient.size() != expected_size) {
      throw std::runtime_error(
          "Internal SCF did not return the requested analytic nuclear "
          "gradient");
    }
    gradient = Eigen::Map<const Eigen::VectorXd>(
        raw_gradient.data(), static_cast<Eigen::Index>(raw_gradient.size()));
  }

  auto wavefunction_ptr =
      std::make_shared<data::Wavefunction>(std::move(wavefunction));

  return {total_energy, wavefunction_ptr, gradient};
}

ScfCalculationResult ScfSolver::run_with_analytic_gradient(
    std::shared_ptr<data::Structure> structure, int charge, int multiplicity,
    BasisOrGuessType basis_or_guess) const {
  this->lock_settings();
  return _run_with_options(structure, charge, multiplicity, basis_or_guess,
                           true);
}

std::pair<double, std::shared_ptr<data::Wavefunction>> ScfSolver::_run_impl(
    std::shared_ptr<data::Structure> structure, int charge, int multiplicity,
    BasisOrGuessType basis_or_guess) const {
  auto result =
      _run_with_options(structure, charge, multiplicity, basis_or_guess, false);
  return {result.energy, result.wavefunction};
}
}  // namespace qdk::chemistry::algorithms::microsoft
