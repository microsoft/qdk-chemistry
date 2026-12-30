// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <memory>
#include <qdk/chemistry/data/hamiltonian_containers/dfthc.hpp>
#include <qdk/chemistry/data/orbitals.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <stdexcept>
#include <string>

#include "../hdf5_serialization.hpp"
#include "../json_serialization.hpp"

namespace qdk::chemistry::data {

DFTHCHamiltonianContainer::DFTHCHamiltonianContainer(
    const Eigen::MatrixXd& one_body_integrals,
    const Eigen::VectorXd& u_matrices, const Eigen::VectorXd& w_matrices,
    const Eigen::MatrixXd& wb_matrix, std::shared_ptr<Orbitals> orbitals,
    double core_energy, const Eigen::MatrixXd& inactive_fock_matrix,
    HamiltonianType type)
    : HamiltonianContainer(one_body_integrals, orbitals, core_energy,
                           inactive_fock_matrix, type),
      _u(u_matrices),
      _w(w_matrices),
      _wb(wb_matrix) {
  QDK_LOG_TRACE_ENTERING();

  validate_integral_dimensions();
  validate_restrictedness_consistency();
  validate_active_space_dimensions();

  // get_lambda() treats the W entries as the eigenvalues of the fragment
  // M^{rc} = sum_b W^{rc}_b u^r_b u^r_b^T, which is only true when each basis
  // row is a unit vector, so check here.
  if (has_two_body_integrals()) {
    if (!_u.allFinite() || !_w.allFinite() || !_wb.allFinite()) {
      throw std::invalid_argument(
          "DFTHC Hamiltonian factors contain a non-finite value.");
    }

    const size_t norb = get_num_orbitals();
    const size_t R = get_num_ranks();
    const size_t B = get_num_bases();
    for (size_t r = 0; r < R; ++r) {
      for (size_t b = 0; b < B; ++b) {
        const Eigen::Map<const Eigen::VectorXd> basis(
            _u.data() + (r * B + b) * norb, static_cast<Eigen::Index>(norb));
        const double deviation = std::abs(basis.squaredNorm() - 1.0);
        if (deviation > 1e-8) {
          throw std::invalid_argument(
              "DFTHC Hamiltonian basis row (rank " + std::to_string(r) +
              ", basis " + std::to_string(b) +
              ") is not normalized: its squared norm is " +
              std::to_string(basis.squaredNorm()) +
              ". Rescale the row to unit length and fold its norm into the "
              "corresponding W entries.");
        }
      }
    }
  }

  if (!is_valid()) {
    throw std::invalid_argument(
        "Tried to generate invalid DFTHC Hamiltonian object.");
  }
}

DFTHCHamiltonianContainer::DFTHCHamiltonianContainer(
    const Eigen::MatrixXd& one_body_integrals,
    const Eigen::VectorXd& u_matrices, const Eigen::VectorXd& w_matrices,
    std::shared_ptr<Orbitals> orbitals, double core_energy,
    const Eigen::MatrixXd& inactive_fock_matrix, HamiltonianType type)
    : DFTHCHamiltonianContainer(
          one_body_integrals, u_matrices, w_matrices,
          Eigen::MatrixXd::Zero(
              one_body_integrals.rows() > 0
                  ? w_matrices.size() / one_body_integrals.rows()
                  : 0,
              1),
          orbitals, core_energy, inactive_fock_matrix, type) {
  QDK_LOG_TRACE_ENTERING();
  if (get_num_bases() != get_num_orbitals()) {
    throw std::invalid_argument(
        "Ordinary DF requires U of size R*N*N and W of size R*N.");
  }
}

// === HamiltonianContainer overrides ===

std::unique_ptr<HamiltonianContainer> DFTHCHamiltonianContainer::clone() const {
  QDK_LOG_TRACE_ENTERING();
  auto [h1_alpha, h1_beta] = get_one_body_integrals();
  Eigen::MatrixXd fock_alpha = Eigen::MatrixXd::Zero(0, 0);
  if (has_inactive_fock_matrix()) {
    auto [fa, fb] = get_inactive_fock_matrix();
    fock_alpha = fa;
  }
  return std::make_unique<DFTHCHamiltonianContainer>(
      h1_alpha, _u, _w, _wb, _orbitals, _core_energy, fock_alpha, _type);
}

std::string DFTHCHamiltonianContainer::get_container_type() const {
  QDK_LOG_TRACE_ENTERING();
  return "dfthc";
}

std::tuple<const Eigen::VectorXd&, const Eigen::VectorXd&,
           const Eigen::VectorXd&>
DFTHCHamiltonianContainer::get_two_body_integrals() const {
  QDK_LOG_TRACE_ENTERING();
  if (!has_two_body_integrals()) {
    throw std::runtime_error("DFTHC Hamiltonian two-body integrals not set");
  }
  if (!_cached_two_body) {
    _build_two_body_cache();
  }
  // Restricted: all three channels share the same data
  return std::make_tuple(std::cref(*_cached_two_body),
                         std::cref(*_cached_two_body),
                         std::cref(*_cached_two_body));
}

double DFTHCHamiltonianContainer::get_two_body_element(unsigned i, unsigned j,
                                                       unsigned k, unsigned l,
                                                       SpinChannel) const {
  QDK_LOG_TRACE_ENTERING();
  if (!has_two_body_integrals()) {
    throw std::runtime_error("DFTHC Hamiltonian two-body integrals not set");
  }
  size_t norb = get_num_orbitals();
  if (i >= norb || j >= norb || k >= norb || l >= norb) {
    throw std::out_of_range("Orbital index out of range");
  }

  if (_cached_two_body) {
    size_t idx = i * norb * norb * norb + j * norb * norb + k * norb + l;
    return (*_cached_two_body)(idx);
  }

  const size_t R = get_num_ranks();
  const size_t B = get_num_bases();
  const size_t C = get_num_copies();

  double element = 0.0;
  for (size_t r = 0; r < R; ++r) {
    const double* u_rank = _u.data() + r * B * norb;
    const double* w_rank = _w.data() + r * B * C;
    for (size_t c = 0; c < C; ++c) {
      // M^{rc}_{pq} = sum_b W^{rc}_b U^r_{bp} U^r_{bq}, evaluated only at the
      // two orbital pairs this element needs.
      double m_ij = 0.0;
      double m_kl = 0.0;
      for (size_t b = 0; b < B; ++b) {
        const double weight = w_rank[b * C + c];
        const double* basis = u_rank + b * norb;
        m_ij += weight * basis[i] * basis[j];
        m_kl += weight * basis[k] * basis[l];
      }
      element += m_ij * m_kl;
    }
  }
  return element;
}

bool DFTHCHamiltonianContainer::has_two_body_integrals() const {
  QDK_LOG_TRACE_ENTERING();
  return _u.size() > 0 && _w.size() > 0;
}

bool DFTHCHamiltonianContainer::is_restricted() const {
  QDK_LOG_TRACE_ENTERING();
  return true;  // DFTHC container is always restricted (spin-free)
}

bool DFTHCHamiltonianContainer::is_valid() const {
  QDK_LOG_TRACE_ENTERING();
  // Check if essential data is present
  if (!has_one_body_integrals()) return false;
  if (!has_two_body_integrals()) return false;
  if (!has_orbitals()) return false;

  // Check dimension consistency
  try {
    validate_integral_dimensions();
  } catch (const std::exception&) {
    return false;
  }

  return true;
}

// === Two-body reconstruction ===

Eigen::VectorXd DFTHCHamiltonianContainer::reconstruct_two_body_integrals()
    const {
  //   h2_{pqrs} = Σ_{t,c} M^{tc}_{pq} M^{tc}_{rs},
  //   M^{tc}_{pq} = Σ_b W^{tc}_b U^t_{bp} U^t_{bq},
  // where t indexes ranks and c copies, and p,q,r,s are orbitals. The loop
  // below names the rank index r for symmetry with R; it is not an orbital.
  size_t norb = get_num_orbitals();
  size_t R = get_num_ranks();
  size_t B = get_num_bases();
  size_t C = get_num_copies();
  size_t norb2 = norb * norb;

  Eigen::VectorXd h2 = Eigen::VectorXd::Zero(norb2 * norb2);
  Eigen::Map<
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
      h2_matrix(h2.data(), norb2, norb2);

  for (size_t r = 0; r < R; ++r) {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>
        Ur(_u.data() + r * B * norb, B, norb);  // U^r : [B x N]
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>
        Wr(_w.data() + r * B * C, B, C);  // W^r : [B x C]

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        pair_products(B, norb2);
    for (size_t b = 0; b < B; ++b) {
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                               Eigen::RowMajor>>
          basis_outer_product(pair_products.row(b).data(), norb, norb);
      basis_outer_product.noalias() = Ur.row(b).transpose() * Ur.row(b);
    }

    Eigen::MatrixXd M = Wr.transpose() * pair_products;
    h2_matrix.noalias() += M.transpose() * M;
  }

  return h2;
}

void DFTHCHamiltonianContainer::_build_two_body_cache() const {
  QDK_LOG_TRACE_ENTERING();
  _cached_two_body =
      std::make_shared<Eigen::VectorXd>(reconstruct_two_body_integrals());
}

// === DFTHC-specific accessors ===

const Eigen::VectorXd& DFTHCHamiltonianContainer::get_u_matrices() const {
  return _u;
}

const Eigen::VectorXd& DFTHCHamiltonianContainer::get_w_matrices() const {
  return _w;
}

const Eigen::MatrixXd& DFTHCHamiltonianContainer::get_wb_matrix() const {
  return _wb;
}

size_t DFTHCHamiltonianContainer::get_num_orbitals() const {
  return static_cast<size_t>(std::get<0>(get_one_body_integrals()).rows());
}

size_t DFTHCHamiltonianContainer::get_num_ranks() const {
  return static_cast<size_t>(_wb.rows());
}

size_t DFTHCHamiltonianContainer::get_num_bases() const {
  // Inferred from U [R*B*N]; guard against an empty factorization.
  size_t denom = get_num_ranks() * get_num_orbitals();
  return denom == 0 ? 0 : static_cast<size_t>(_u.size()) / denom;
}

size_t DFTHCHamiltonianContainer::get_num_copies() const {
  return static_cast<size_t>(_wb.cols());
}

Eigen::MatrixXd DFTHCHamiltonianContainer::get_h1_prime() const {
  // Adjusted one-body matrix h^(1)' :cite:`Low2025` (Eq. 36).
  // Writing the rank-r copy-c leaf as
  //   M^{rc}_{pq} = Σ_{b∈[B]} w_b^{rc} u^r_{b,p} u^r_{b,q},
  // the three accumulated corrections are
  //   h1'_{pq} = h1_{pq} - ½ Σ_{rc} (M^{rc} M^{rc})_{pq}  (a) normal-order
  //                      + Σ_{rc} tr(M^{rc}) M^{rc}_{pq}  (b)
  //                      - Σ_{rc} wB^{rc} M^{rc}_{pq}     (c)
  //
  // Term (a) has no counterpart in Eq. 36 as printed, because the paper writes
  // the two-body term as a plain product of E operators while this container
  // stores h2 = (pq|rs) normal-ordered, i.e.
  //   H = E_core + Σ h1_{pq} E_pq + ½ Σ h2_{pqrs} (E_pq E_rs - δ_qr E_ps).
  // Unpacking that -½ δ_qr E_ps piece leaves the one-body remainder
  // -½ Σ_s h2_{pssq} = -½ Σ_{rc} (M^{rc} M^{rc})_{pq}.
  size_t norb = get_num_orbitals();
  size_t R = get_num_ranks();
  size_t B = get_num_bases();
  size_t C = get_num_copies();

  auto [h1_alpha, h1_beta] = get_one_body_integrals();
  Eigen::MatrixXd h1 = 0.5 * (h1_alpha + h1_beta);

  for (size_t r = 0; r < R; ++r) {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>
        Ur(_u.data() + r * B * norb, B, norb);

    for (size_t c = 0; c < C; ++c) {
      Eigen::MatrixXd scaled(B, norb);
      for (size_t b = 0; b < B; ++b) {
        double w_rbc = _w(r * B * C + b * C + c);
        scaled.row(b) = w_rbc * Ur.row(b);
      }

      Eigen::MatrixXd Mrc = Ur.transpose() * scaled;
      h1.noalias() -= 0.5 * (Mrc * Mrc);
      h1 += Mrc.trace() * Mrc;
      h1 -= _wb(r, c) * Mrc;
    }
  }

  return h1;
}

double DFTHCHamiltonianContainer::get_lambda() const {
  Eigen::MatrixXd h1p = get_h1_prime();

  if (!h1p.isApprox(h1p.transpose())) {
    throw std::runtime_error(
        "the adjusted one-body matrix is not symmetric, so its one-norm is "
        "not the sum of the absolute eigenvalues and lambda is undefined.");
  }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(h1p);
  if (solver.info() != Eigen::Success) {
    throw std::runtime_error(
        "DFTHCHamiltonianContainer::get_lambda: failed to diagonalize the "
        "adjusted one-body matrix.");
  }
  double one_body_norm = solver.eigenvalues().array().abs().sum();

  size_t R = get_num_ranks();
  size_t B = get_num_bases();
  size_t C = get_num_copies();

  auto W = [&](size_t r, size_t b, size_t c) -> double {
    return _w(r * B * C + b * C + c);
  };

  double two_body_norm = 0.0;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      double sum_abs_w = 0.0;
      for (size_t b = 0; b < B; ++b) {
        sum_abs_w += std::abs(W(r, b, c));
      }
      double term = std::abs(_wb(r, c)) + sum_abs_w;
      two_body_norm += term * term;
    }
  }

  return one_body_norm + 0.25 * two_body_norm;
}
// === Serialization ===

nlohmann::json DFTHCHamiltonianContainer::to_json() const {
  QDK_LOG_TRACE_ENTERING();
  nlohmann::json j;
  j["version"] = SERIALIZATION_VERSION;
  j["container_type"] = "dfthc";

  auto [h1_alpha, h1_beta] = get_one_body_integrals();
  j["one_body_integrals"] = matrix_to_json(h1_alpha);
  j["u_matrices"] = vector_to_json(_u);
  j["w_matrices"] = vector_to_json(_w);
  j["wb_matrix"] = matrix_to_json(_wb);
  j["num_ranks"] = get_num_ranks();
  j["num_bases"] = get_num_bases();
  j["num_copies"] = get_num_copies();
  j["core_energy"] = _core_energy;
  j["type"] =
      (_type == HamiltonianType::Hermitian) ? "Hermitian" : "NonHermitian";
  j["is_restricted"] = is_restricted();

  // Orbitals are guaranteed non-null by the base container constructor.
  j["orbitals"] = _orbitals->to_json();

  if (has_inactive_fock_matrix()) {
    auto [fock_a, fock_b] = get_inactive_fock_matrix();
    j["inactive_fock_matrix"] = matrix_to_json(fock_a);
  }

  return j;
}

std::unique_ptr<DFTHCHamiltonianContainer> DFTHCHamiltonianContainer::from_json(
    const nlohmann::json& j) {
  QDK_LOG_TRACE_ENTERING();
  validate_serialization_version(SERIALIZATION_VERSION, j.at("version"));

  auto h1 = json_to_matrix(j.at("one_body_integrals"));
  auto u = json_to_vector(j.at("u_matrices"));
  auto w = json_to_vector(j.at("w_matrices"));
  auto wb = json_to_matrix(j.at("wb_matrix"));
  double core_energy = j.at("core_energy");
  const std::size_t num_ranks = j.at("num_ranks").get<std::size_t>();
  const std::size_t num_bases = j.at("num_bases").get<std::size_t>();
  const std::size_t num_copies = j.at("num_copies").get<std::size_t>();

  // Optional: an absent "type" key defaults to Hermitian.
  HamiltonianType type = HamiltonianType::Hermitian;
  if (j.contains("type") && j.at("type").get<std::string>() == "NonHermitian") {
    type = HamiltonianType::NonHermitian;
  }

  auto orbitals = Orbitals::from_json(j.at("orbitals"));

  Eigen::MatrixXd fock = Eigen::MatrixXd::Zero(0, 0);
  if (j.contains("inactive_fock_matrix")) {
    fock = json_to_matrix(j.at("inactive_fock_matrix"));
  }

  auto container = std::make_unique<DFTHCHamiltonianContainer>(
      h1, u, w, wb, orbitals, core_energy, fock, type);
  if (container->get_num_ranks() != num_ranks ||
      container->get_num_bases() != num_bases ||
      container->get_num_copies() != num_copies) {
    throw std::invalid_argument(
        "DFTHCHamiltonianContainer: serialized shape does not match the "
        "factor buffers.");
  }
  return container;
}

void DFTHCHamiltonianContainer::to_hdf5(H5::Group& group) const {
  QDK_LOG_TRACE_ENTERING();
  H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);

  H5::Attribute version_attr =
      group.createAttribute("version", string_type, H5::DataSpace(H5S_SCALAR));
  std::string v(SERIALIZATION_VERSION);
  version_attr.write(string_type, v);

  H5::Attribute ct_attr = group.createAttribute("container_type", string_type,
                                                H5::DataSpace(H5S_SCALAR));
  std::string ct("dfthc");
  ct_attr.write(string_type, ct);

  // Scalars live in a "metadata" subgroup, matching the other Hamiltonian
  // containers (cholesky.cpp, canonical_four_center.cpp, sparse.cpp) and the
  // layout the Python readers expect.
  H5::Group metadata_group = group.createGroup("metadata");
  metadata_group
      .createAttribute("core_energy", H5::PredType::NATIVE_DOUBLE,
                       H5::DataSpace(H5S_SCALAR))
      .write(H5::PredType::NATIVE_DOUBLE, &_core_energy);

  hsize_t r_val = get_num_ranks(), b_val = get_num_bases(),
          c_val = get_num_copies();
  metadata_group
      .createAttribute("num_ranks", H5::PredType::NATIVE_HSIZE,
                       H5::DataSpace(H5S_SCALAR))
      .write(H5::PredType::NATIVE_HSIZE, &r_val);
  metadata_group
      .createAttribute("num_bases", H5::PredType::NATIVE_HSIZE,
                       H5::DataSpace(H5S_SCALAR))
      .write(H5::PredType::NATIVE_HSIZE, &b_val);
  metadata_group
      .createAttribute("num_copies", H5::PredType::NATIVE_HSIZE,
                       H5::DataSpace(H5S_SCALAR))
      .write(H5::PredType::NATIVE_HSIZE, &c_val);

  std::string type_str =
      (_type == HamiltonianType::Hermitian) ? "Hermitian" : "NonHermitian";
  H5::StrType type_string_type(H5::PredType::C_S1, type_str.length() + 1);
  metadata_group
      .createAttribute("type", type_string_type, H5::DataSpace(H5S_SCALAR))
      .write(type_string_type, type_str.c_str());

  hbool_t is_restricted_flag = is_restricted() ? 1 : 0;
  metadata_group
      .createAttribute("is_restricted", H5::PredType::NATIVE_HBOOL,
                       H5::DataSpace(H5S_SCALAR))
      .write(H5::PredType::NATIVE_HBOOL, &is_restricted_flag);

  auto [h1_alpha, h1_beta] = get_one_body_integrals();
  save_matrix_to_group(group, "one_body_integrals", h1_alpha);
  save_vector_to_group(group, "u_matrices", _u);
  save_vector_to_group(group, "w_matrices", _w);
  save_matrix_to_group(group, "wb_matrix", _wb);

  if (has_inactive_fock_matrix()) {
    auto [fock_a, fock_b] = get_inactive_fock_matrix();
    save_matrix_to_group(group, "inactive_fock_matrix", fock_a);
  }

  // Orbitals are guaranteed non-null by the base container constructor.
  H5::Group orb_group = group.createGroup("orbitals");
  _orbitals->to_hdf5(orb_group);
}

std::unique_ptr<DFTHCHamiltonianContainer> DFTHCHamiltonianContainer::from_hdf5(
    H5::Group& group) {
  QDK_LOG_TRACE_ENTERING();

  H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);
  H5::Attribute version_attr = hdf5::open_scalar_attribute(group, "version");
  std::string version;
  version_attr.read(string_type, version);
  validate_serialization_version(SERIALIZATION_VERSION, version);

  double core_energy;
  H5::Group metadata_group = group.openGroup("metadata");
  hdf5::open_scalar_attribute(metadata_group, "core_energy")
      .read(H5::PredType::NATIVE_DOUBLE, &core_energy);

  hsize_t num_ranks, num_bases, num_copies;
  hdf5::open_scalar_attribute(metadata_group, "num_ranks")
      .read(H5::PredType::NATIVE_HSIZE, &num_ranks);
  hdf5::open_scalar_attribute(metadata_group, "num_bases")
      .read(H5::PredType::NATIVE_HSIZE, &num_bases);
  hdf5::open_scalar_attribute(metadata_group, "num_copies")
      .read(H5::PredType::NATIVE_HSIZE, &num_copies);

  // Optional: an absent "type" attribute defaults to Hermitian.
  HamiltonianType type = HamiltonianType::Hermitian;
  if (metadata_group.attrExists("type")) {
    H5::Attribute type_attr =
        hdf5::open_scalar_attribute(metadata_group, "type");
    std::string type_str;
    type_attr.read(type_attr.getStrType(), type_str);
    if (type_str == "NonHermitian") {
      type = HamiltonianType::NonHermitian;
    }
  }

  auto h1 = load_matrix_from_group(group, "one_body_integrals");
  auto u = load_vector_from_group(group, "u_matrices");
  auto w = load_vector_from_group(group, "w_matrices");
  auto wb = load_matrix_from_group(group, "wb_matrix");

  H5::Group orb_group = group.openGroup("orbitals");
  std::shared_ptr<Orbitals> orbitals = Orbitals::from_hdf5(orb_group);

  Eigen::MatrixXd fock = Eigen::MatrixXd::Zero(0, 0);
  if (group.nameExists("inactive_fock_matrix")) {
    fock = load_matrix_from_group(group, "inactive_fock_matrix");
  }

  auto container = std::make_unique<DFTHCHamiltonianContainer>(
      h1, u, w, wb, orbitals, core_energy, fock, type);
  if (container->get_num_ranks() != num_ranks ||
      container->get_num_bases() != num_bases ||
      container->get_num_copies() != num_copies) {
    throw std::invalid_argument(
        "DFTHCHamiltonianContainer: serialized shape does not match the "
        "factor buffers.");
  }
  return container;
}

// === Validation ===

void DFTHCHamiltonianContainer::validate_integral_dimensions() const {
  QDK_LOG_TRACE_ENTERING();
  HamiltonianContainer::validate_integral_dimensions();

  size_t norb = get_num_orbitals();
  size_t R = get_num_ranks();
  size_t C = get_num_copies();
  if (R == 0) {
    throw std::invalid_argument(
        "DFTHC Hamiltonian must have at least one rank, got 0.");
  }
  if (C == 0) {
    throw std::invalid_argument(
        "DFTHC Hamiltonian must have at least one copy, got 0.");
  }
  if (norb == 0) {
    throw std::invalid_argument("Number of active orbitals must be positive.");
  }
  if (static_cast<size_t>(_u.size()) % (R * norb) != 0) {
    throw std::invalid_argument(
        "U matrices size " + std::to_string(_u.size()) +
        " is not a multiple of R*N = " + std::to_string(R * norb) +
        " (R=" + std::to_string(R) + ", N=" + std::to_string(norb) + ").");
  }
  size_t B = static_cast<size_t>(_u.size()) / (R * norb);
  if (B == 0) {
    throw std::invalid_argument(
        "DFTHC Hamiltonian must have at least one basis, got 0.");
  }
  size_t expected_w = R * B * C;
  if (static_cast<size_t>(_w.size()) != expected_w) {
    throw std::invalid_argument(
        "W matrices size mismatch: expected R*B*C = " +
        std::to_string(expected_w) + " (R=" + std::to_string(R) +
        ", B=" + std::to_string(B) + ", C=" + std::to_string(C) + "), got " +
        std::to_string(_w.size()) + ".");
  }
}

// === Hashing ===

void DFTHCHamiltonianContainer::hash_update(
    qdk::chemistry::utils::HashContext& ctx) const {
  HamiltonianContainer::hash_update(ctx);
  hash_value(ctx, get_container_type());
  hash_value(ctx, static_cast<int64_t>(get_num_ranks()));
  hash_value(ctx, static_cast<int64_t>(get_num_bases()));
  hash_value(ctx, static_cast<int64_t>(get_num_copies()));
  hash_value(ctx, _u);
  hash_value(ctx, _w);
  hash_value(ctx, _wb);
}

}  // namespace qdk::chemistry::data
