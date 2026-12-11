// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <H5Cpp.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <limits>
#include <numeric>
#include <qdk/chemistry/data/symmetry/spin_channel_indices.hpp>
#include <qdk/chemistry/data/wavefunction.hpp>
#include <qdk/chemistry/data/wavefunction_containers/amplitude_container.hpp>
#include <qdk/chemistry/data/wavefunction_containers/mps_wavefunction.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <variant>

#include "filename_utils.hpp"
#include "hdf5_error_handling.hpp"
#include "hdf5_serialization.hpp"
#include "json_serialization.hpp"
#include "orbital_entropy.hpp"

namespace qdk::chemistry::data {
namespace detail {
std::shared_ptr<ContainerTypes::MatrixVariant> add_matrix_variants(
    const ContainerTypes::MatrixVariant& mat1,
    const ContainerTypes::MatrixVariant& mat2) {
  QDK_LOG_TRACE_ENTERING();
  return std::visit(
      [](const auto& m1,
         const auto& m2) -> std::shared_ptr<ContainerTypes::MatrixVariant> {
        if constexpr (std::is_same_v<std::decay_t<decltype(m1)>,
                                     std::decay_t<decltype(m2)>>) {
          using MatType = std::decay_t<decltype(m1)>;
          return std::make_shared<ContainerTypes::MatrixVariant>(
              std::in_place_type<MatType>, m1 + m2);
        } else {
          throw std::runtime_error(
              "Cannot add ContainerTypes::MatrixVariants of different types");
        }
      },
      mat1, mat2);
}

std::shared_ptr<ContainerTypes::VectorVariant> add_vector_variants(
    const ContainerTypes::VectorVariant& vec1,
    const ContainerTypes::VectorVariant& vec2) {
  QDK_LOG_TRACE_ENTERING();
  return std::visit(
      [](const auto& v1,
         const auto& v2) -> std::shared_ptr<ContainerTypes::VectorVariant> {
        if constexpr (std::is_same_v<std::decay_t<decltype(v1)>,
                                     std::decay_t<decltype(v2)>>) {
          using VecType = std::decay_t<decltype(v1)>;
          return std::make_shared<ContainerTypes::VectorVariant>(
              std::in_place_type<VecType>, v1 + v2);
        } else {
          throw std::runtime_error(
              "Cannot add ContainerTypes::VectorVariants of different types");
        }
      },
      vec1, vec2);
}

bool is_matrix_variant_complex(const ContainerTypes::MatrixVariant& variant) {
  QDK_LOG_TRACE_ENTERING();
  return std::holds_alternative<Eigen::MatrixXcd>(variant);
}

bool is_vector_variant_complex(const ContainerTypes::VectorVariant& variant) {
  QDK_LOG_TRACE_ENTERING();
  return std::holds_alternative<Eigen::VectorXcd>(variant);
}

std::shared_ptr<ContainerTypes::VectorVariant>
transpose_ijkl_klij_vector_variant(const ContainerTypes::VectorVariant& variant,
                                   size_t norbs) {
  QDK_LOG_TRACE_ENTERING();
  return std::visit(
      [norbs](
          const auto& vec) -> std::shared_ptr<ContainerTypes::VectorVariant> {
        using VecType = std::decay_t<decltype(vec)>;

        VecType output(vec.size());
        output.setZero();

        const size_t norbs2 = norbs * norbs;
        const size_t norbs3 = norbs2 * norbs;

        for (size_t i = 0; i < norbs; ++i)
          for (size_t j = 0; j < norbs; ++j)
            for (size_t k = 0; k < norbs; ++k)
              for (size_t l = 0; l < norbs; ++l) {
                Eigen::Index new_index = static_cast<Eigen::Index>(
                    k * norbs3 + l * norbs2 + i * norbs + j);
                Eigen::Index index = static_cast<Eigen::Index>(
                    i * norbs3 + j * norbs2 + k * norbs + l);
                output(new_index) = vec(index);
              }
        return make_shared<ContainerTypes::VectorVariant>(
            std::in_place_type<VecType>, output);
      },
      variant);
}

void consolidate_determinants(std::vector<Configuration>& determinants,
                              ContainerTypes::VectorVariant& coefficients,
                              double threshold) {
  if (determinants.empty()) {
    return;
  }

  std::visit(
      [&determinants, threshold](auto& coef_vec) {
        using VecType = std::decay_t<decltype(coef_vec)>;
        using ScalarType = typename VecType::Scalar;

        // Use a map with string keys to consolidate determinants
        std::map<std::string, std::pair<Configuration, ScalarType>> det_map;

        for (Eigen::Index i = 0; i < coef_vec.size(); ++i) {
          std::string key = determinants[i].to_string();
          auto it = det_map.find(key);
          if (it == det_map.end()) {
            det_map[key] = std::make_pair(determinants[i], coef_vec[i]);
          } else {
            it->second.second += coef_vec[i];
          }
        }

        // Rebuild vectors, filtering out near-zero coefficients
        determinants.clear();
        std::vector<ScalarType> new_coeffs;

        for (const auto& [key, det_coef] : det_map) {
          if (std::abs(det_coef.second) > threshold) {
            determinants.push_back(det_coef.first);
            new_coeffs.push_back(det_coef.second);
          }
        }

        // Resize and copy back to the Eigen vector
        coef_vec.resize(new_coeffs.size());
        for (size_t i = 0; i < new_coeffs.size(); ++i) {
          coef_vec[i] = new_coeffs[i];
        }
      },
      coefficients);
}

}  // namespace detail

// WavefunctionContainer constructor
WavefunctionContainer::WavefunctionContainer(WavefunctionType type)
    : WavefunctionContainer(std::nullopt,        // one_rdm_spin_traced
                            std::nullopt,        // one_rdm_aa
                            std::nullopt,        // one_rdm_bb
                            std::nullopt,        // two_rdm_spin_traced
                            std::nullopt,        // two_rdm_aaaa
                            std::nullopt,        // two_rdm_aabb
                            std::nullopt,        // two_rdm_bbbb
                            OrbitalEntropies{},  // entropies
                            type) {
  QDK_LOG_TRACE_ENTERING();
}

WavefunctionContainer::WavefunctionContainer(
    const std::optional<ContainerTypes::MatrixVariant>& one_rdm_spin_traced,
    const std::optional<ContainerTypes::VectorVariant>& two_rdm_spin_traced,
    const OrbitalEntropies& entropies, WavefunctionType type)
    : WavefunctionContainer(one_rdm_spin_traced,
                            std::nullopt,  // one_rdm_aa
                            std::nullopt,  // one_rdm_bb
                            two_rdm_spin_traced,
                            std::nullopt,  // two_rdm_aaaa
                            std::nullopt,  // two_rdm_aabb
                            std::nullopt,  // two_rdm_bbbb
                            entropies, type) {
  QDK_LOG_TRACE_ENTERING();
}

WavefunctionContainer::WavefunctionContainer(
    const std::optional<ContainerTypes::MatrixVariant>& one_rdm_spin_traced,
    const std::optional<ContainerTypes::MatrixVariant>& one_rdm_aa,
    const std::optional<ContainerTypes::MatrixVariant>& one_rdm_bb,
    const std::optional<ContainerTypes::VectorVariant>& two_rdm_spin_traced,
    const std::optional<ContainerTypes::VectorVariant>& two_rdm_aaaa,
    const std::optional<ContainerTypes::VectorVariant>& two_rdm_aabb,
    const std::optional<ContainerTypes::VectorVariant>& two_rdm_bbbb,
    const OrbitalEntropies& entropies, WavefunctionType type)
    : WavefunctionContainer(
          one_rdm_spin_traced.has_value()
              ? std::make_shared<MatrixVariant>(one_rdm_spin_traced.value())
              : nullptr,
          two_rdm_spin_traced.has_value()
              ? std::make_shared<VectorVariant>(two_rdm_spin_traced.value())
              : nullptr,
          make_spin_diagonal_rank2_sbt_variant(one_rdm_aa, one_rdm_bb),
          make_spin_diagonal_rank4_sbt_variant(two_rdm_aaaa, two_rdm_aabb,
                                               two_rdm_bbbb),
          entropies, type) {
  QDK_LOG_TRACE_ENTERING();
}

WavefunctionContainer::WavefunctionContainer(
    std::shared_ptr<MatrixVariant> one_rdm_spin_traced,
    std::shared_ptr<VectorVariant> two_rdm_spin_traced,
    std::shared_ptr<const SymmetryBlockedTensorVariant<2>> active_one_rdm,
    std::shared_ptr<const SymmetryBlockedTensorVariant<4>> active_two_rdm,
    const OrbitalEntropies& entropies, WavefunctionType type)
    : _type(type),
      _one_rdm_spin_traced(std::move(one_rdm_spin_traced)),
      _two_rdm_spin_traced(std::move(two_rdm_spin_traced)),
      _active_one_rdm(std::move(active_one_rdm)),
      _active_two_rdm(std::move(active_two_rdm)),
      _entropies(entropies) {
  QDK_LOG_TRACE_ENTERING();
}

// ---- v1 spin-dependent / spin-traced accessors ----------------------------

std::tuple<ContainerTypes::MatrixVariant, ContainerTypes::MatrixVariant>
WavefunctionContainer::get_active_one_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return std::visit(
      [&](const auto& sbt) -> std::tuple<ContainerTypes::MatrixVariant,
                                         ContainerTypes::MatrixVariant> {
        return std::make_tuple(ContainerTypes::MatrixVariant{sbt.block(
                                   {axes::alpha(), axes::alpha()})},
                               ContainerTypes::MatrixVariant{
                                   sbt.block({axes::beta(), axes::beta()})});
      },
      active_one_rdm());
}

const ContainerTypes::MatrixVariant&
WavefunctionContainer::get_active_one_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  if (!has_one_rdm_spin_traced()) {
    throw std::runtime_error("Spin-traced one-body RDM not set");
  }
  if (_one_rdm_spin_traced != nullptr) {
    return *_one_rdm_spin_traced;
  }
  // Derive from the SBT.
  if (_active_one_rdm) {
    auto aa = std::visit(
        [&](const auto& sbt) -> ContainerTypes::MatrixVariant {
          return ContainerTypes::MatrixVariant{
              sbt.block({axes::alpha(), axes::alpha()})};
        },
        *_active_one_rdm);
    auto bb = std::visit(
        [&](const auto& sbt) -> ContainerTypes::MatrixVariant {
          return ContainerTypes::MatrixVariant{
              sbt.block({axes::beta(), axes::beta()})};
        },
        *_active_one_rdm);
    _one_rdm_spin_traced = detail::add_matrix_variants(aa, bb);
    return *_one_rdm_spin_traced;
  }
  throw std::runtime_error("No spin-traced one-body RDMs are set");
}

std::tuple<ContainerTypes::VectorVariant, ContainerTypes::VectorVariant,
           ContainerTypes::VectorVariant>
WavefunctionContainer::get_active_two_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();

  return std::visit(
      [&](const auto& sbt) -> std::tuple<ContainerTypes::VectorVariant,
                                         ContainerTypes::VectorVariant,
                                         ContainerTypes::VectorVariant> {
        return std::make_tuple(
            ContainerTypes::VectorVariant{sbt.block(
                {axes::alpha(), axes::alpha(), axes::alpha(), axes::alpha()})},
            ContainerTypes::VectorVariant{sbt.block(
                {axes::alpha(), axes::alpha(), axes::beta(), axes::beta()})},
            ContainerTypes::VectorVariant{sbt.block(
                {axes::beta(), axes::beta(), axes::beta(), axes::beta()})});
      },
      active_two_rdm());
}

const ContainerTypes::VectorVariant&
WavefunctionContainer::get_active_two_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  if (!has_two_rdm_spin_traced()) {
    throw std::runtime_error("Spin-traced two-body RDM not set");
  }
  if (_two_rdm_spin_traced != nullptr) {
    return *_two_rdm_spin_traced;
  }
  // Derive from the SBT.
  if (_active_two_rdm) {
    auto extract = [&](const SymmetryLabel& p, const SymmetryLabel& q,
                       const SymmetryLabel& r, const SymmetryLabel& s) {
      return std::visit(
          [&](const auto& sbt) -> ContainerTypes::VectorVariant {
            return ContainerTypes::VectorVariant{sbt.block({p, q, r, s})};
          },
          *_active_two_rdm);
    };
    auto aabb =
        extract(axes::alpha(), axes::alpha(), axes::beta(), axes::beta());
    auto aaaa =
        extract(axes::alpha(), axes::alpha(), axes::alpha(), axes::alpha());

    // For restricted closed-shell, exploit aaaa=bbbb and aabb=bbaa to skip
    // the transpose: spin-traced = 2*aaaa + 2*aabb. (Matches the legacy
    // shortcut and is faster for the common path.)
    if (_is_restricted_closed_shell()) {
      auto double_aabb = detail::multiply_vector_variant(aabb, 2.0);
      auto double_aaaa = detail::multiply_vector_variant(aaaa, 2.0);
      _two_rdm_spin_traced =
          detail::add_vector_variants(*double_aabb, *double_aaaa);
      return *_two_rdm_spin_traced;
    }

    auto bbbb = extract(axes::beta(), axes::beta(), axes::beta(), axes::beta());
    auto two_rdm_ss_part = detail::add_vector_variants(aaaa, bbbb);
    auto two_rdm_spin_bbaa = detail::transpose_ijkl_klij_vector_variant(
        aabb,
        spin_channel_indices(get_orbitals()->active_indices(), axes::alpha())
            .size());
    auto two_rdm_os_part =
        detail::add_vector_variants(aabb, *two_rdm_spin_bbaa);

    _two_rdm_spin_traced =
        detail::add_vector_variants(*two_rdm_os_part, *two_rdm_ss_part);
    return *_two_rdm_spin_traced;
  }
  throw std::runtime_error("No spin-traced two-body RDMs are set");
}

bool WavefunctionContainer::_is_restricted_closed_shell() const {
  // "Restricted closed shell" is a spin (S_z) concept: it only applies when the
  // single-particle basis explicitly declares a spin axis. Absent a spin axis
  // the spin-dependent quantities are not derived from this property, so report
  // false rather than consulting the spin-resolved (throwing) accessors.
  auto symmetries = get_orbitals()->symmetries();
  if (!symmetries || !symmetries->has_axis(AxisName::Spin)) {
    return false;
  }
  auto [n_alpha, n_beta] = _read_spin_count(*active_num_particles());
  return get_orbitals()->is_restricted() && (n_alpha == n_beta);
}

std::shared_ptr<const SymmetryBlockedScalar<std::size_t>>
WavefunctionContainer::_make_particle_count(std::size_t n_alpha,
                                            std::size_t n_beta) const {
  using SBS = SymmetryBlockedScalar<std::size_t>;
  auto symmetries = get_orbitals()->symmetries();
  if (symmetries && symmetries->has_axis(AxisName::Spin)) {
    auto sym = std::make_shared<const SymmetryProduct>(
        SymmetryProduct({axes::spin(1, /*equivalent=*/false)}));
    SBS::BlockMap blocks;
    blocks[{axes::alpha()}] = std::make_shared<const std::size_t>(n_alpha);
    blocks[{axes::beta()}] = std::make_shared<const std::size_t>(n_beta);
    return std::make_shared<const SBS>(SBS::SymmetriesArray{sym},
                                       std::move(blocks));
  }
  auto sym =
      std::make_shared<const SymmetryProduct>(SymmetryProduct::trivial());
  SBS::BlockMap blocks;
  blocks[{SymmetryLabel{}}] =
      std::make_shared<const std::size_t>(n_alpha + n_beta);
  return std::make_shared<const SBS>(SBS::SymmetriesArray{sym},
                                     std::move(blocks));
}

std::shared_ptr<const SymmetryBlockedTensor<1>>
WavefunctionContainer::_make_orbital_occupations(
    const Eigen::VectorXd& alpha, const Eigen::VectorXd& beta) const {
  using SBT = SymmetryBlockedTensor<1>;
  auto symmetries = get_orbitals()->symmetries();
  if (symmetries && symmetries->has_axis(AxisName::Spin)) {
    // Alpha and beta occupations are stored independently (non-equivalent
    // spin axis): even restricted orbitals can carry distinct per-spin
    // occupations for open-shell references.
    auto sym = std::make_shared<const SymmetryProduct>(
        SymmetryProduct({axes::spin(1, /*equivalent=*/false)}));
    std::unordered_map<SymmetryLabel, std::size_t> ext;
    ext[axes::alpha()] = static_cast<std::size_t>(alpha.size());
    ext[axes::beta()] = static_cast<std::size_t>(beta.size());
    SBT::BlockMap blocks;
    blocks[{axes::alpha()}] = std::make_shared<const Eigen::VectorXd>(alpha);
    blocks[{axes::beta()}] = std::make_shared<const Eigen::VectorXd>(beta);
    return std::make_shared<const SBT>(
        SBT::SymmetriesArray{sym}, SBT::ExtentsArray{ext}, std::move(blocks));
  }
  auto sym =
      std::make_shared<const SymmetryProduct>(SymmetryProduct::trivial());
  Eigen::VectorXd total = alpha + beta;
  std::unordered_map<SymmetryLabel, std::size_t> ext;
  ext[SymmetryLabel{}] = static_cast<std::size_t>(total.size());
  SBT::BlockMap blocks;
  blocks[{SymmetryLabel{}}] = std::make_shared<const Eigen::VectorXd>(total);
  return std::make_shared<const SBT>(SBT::SymmetriesArray{sym},
                                     SBT::ExtentsArray{ext}, std::move(blocks));
}

std::pair<std::size_t, std::size_t> WavefunctionContainer::_read_spin_count(
    const SymmetryBlockedScalar<std::size_t>& scalar) {
  const auto& symmetries = scalar.symmetries()[0];
  if (!symmetries || !symmetries->has_axis(AxisName::Spin)) {
    throw std::runtime_error(
        "Spin-resolved electron counts are unavailable: the single-particle "
        "basis carries no spin (S_z) axis. Use active_num_particles() / "
        "total_num_particles() for the symmetry-blocked count instead.");
  }
  return {scalar.value(axes::alpha()), scalar.value(axes::beta())};
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
WavefunctionContainer::_read_spin_occupations(
    const SymmetryBlockedTensor<1>& tensor) {
  const auto& symmetries = tensor.symmetries()[0];
  if (!symmetries || !symmetries->has_axis(AxisName::Spin)) {
    throw std::runtime_error(
        "Spin-resolved orbital occupations are unavailable: the "
        "single-particle basis carries no spin (S_z) axis. Use "
        "active_orbital_occupations() / total_orbital_occupations() for the "
        "symmetry-blocked occupations instead.");
  }
  return {tensor.block({axes::alpha()}), tensor.block({axes::beta()})};
}

std::pair<size_t, size_t> WavefunctionContainer::get_total_num_electrons()
    const {
  QDK_LOG_TRACE_ENTERING();
  return _read_spin_count(*total_num_particles());
}

std::pair<size_t, size_t> WavefunctionContainer::get_active_num_electrons()
    const {
  QDK_LOG_TRACE_ENTERING();
  return _read_spin_count(*active_num_particles());
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
WavefunctionContainer::get_total_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _read_spin_occupations(*total_orbital_occupations());
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
WavefunctionContainer::get_active_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _read_spin_occupations(*active_orbital_occupations());
}

bool WavefunctionContainer::has_one_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _active_one_rdm != nullptr ||
         (_is_restricted_closed_shell() && _one_rdm_spin_traced != nullptr);
}

bool WavefunctionContainer::has_one_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _one_rdm_spin_traced != nullptr || has_one_rdm_spin_dependent();
}

bool WavefunctionContainer::has_two_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _active_two_rdm != nullptr;
}

bool WavefunctionContainer::has_two_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _two_rdm_spin_traced != nullptr || has_two_rdm_spin_dependent();
}

// ---- SBT-native RDM accessors --------------------------------------------

const SymmetryBlockedTensorVariant<2>& WavefunctionContainer::active_one_rdm()
    const {
  QDK_LOG_TRACE_ENTERING();
  // Derive the spin-dependent SBT from the spin-traced 1-RDM on demand
  // (restricted closed-shell), caching the result.
  if (!_active_one_rdm && _is_restricted_closed_shell() &&
      _one_rdm_spin_traced != nullptr) {
    auto half = detail::multiply_matrix_variant(*_one_rdm_spin_traced, 0.5);
    _active_one_rdm = std::visit(
        [](const auto& half_block)
            -> std::shared_ptr<const SymmetryBlockedTensorVariant<2>> {
          using Scalar = typename std::decay_t<decltype(half_block)>::Scalar;
          using SBT = SymmetryBlockedTensor<2, Scalar>;
          std::size_t n = static_cast<std::size_t>(half_block.rows());
          auto sym = std::make_shared<const SymmetryProduct>(
              SymmetryProduct({axes::spin(1, /*restricted=*/true)}));
          std::unordered_map<SymmetryLabel, std::size_t> ext;
          ext[axes::alpha()] = n;
          ext[axes::beta()] = n;
          typename SBT::BlockMap blocks;
          blocks[{axes::alpha(), axes::alpha()}] =
              std::make_shared<const Tensor<2, Scalar>>(half_block);
          return std::make_shared<const SymmetryBlockedTensorVariant<2>>(
              std::in_place_type<SBT>,
              SBT(typename SBT::SymmetriesArray{sym, sym},
                  typename SBT::ExtentsArray{ext, ext}, std::move(blocks)));
        },
        *half);
  }
  if (!_active_one_rdm) {
    throw std::runtime_error(
        "Active 1-RDM symmetry-blocked tensor is not available.");
  }
  return *_active_one_rdm;
}

ContainerTypes::MatrixVariant WavefunctionContainer::active_one_rdm_block(
    const SymmetryLabel& row, const SymmetryLabel& col) const {
  return std::visit(
      [&](const auto& sbt) -> ContainerTypes::MatrixVariant {
        return ContainerTypes::MatrixVariant{sbt.block({row, col})};
      },
      active_one_rdm());
}

bool WavefunctionContainer::has_active_one_rdm() const {
  return _active_one_rdm != nullptr;
}

const SymmetryBlockedTensorVariant<4>& WavefunctionContainer::active_two_rdm()
    const {
  QDK_LOG_TRACE_ENTERING();
  if (!_active_two_rdm) {
    throw std::runtime_error(
        "Active 2-RDM symmetry-blocked tensor is not available.");
  }
  return *_active_two_rdm;
}

ContainerTypes::VectorVariant WavefunctionContainer::active_two_rdm_block(
    const SymmetryLabel& p, const SymmetryLabel& q, const SymmetryLabel& r,
    const SymmetryLabel& s) const {
  return std::visit(
      [&](const auto& sbt) -> ContainerTypes::VectorVariant {
        return ContainerTypes::VectorVariant{sbt.block({p, q, r, s})};
      },
      active_two_rdm());
}

bool WavefunctionContainer::has_active_two_rdm() const {
  return _active_two_rdm != nullptr;
}

// entropies
Eigen::VectorXd WavefunctionContainer::get_single_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  // Return pre-computed / cached entropies if available
  if (_entropies.single_orbital) {
    return *_entropies.single_orbital;
  }
  if (!has_one_rdm_spin_dependent() || !has_two_rdm_spin_dependent()) {
    throw std::runtime_error(
        "Spin-dependent one- and two-body RDMs must be set to evaluate "
        "single-orbital entropies");
  }

  const auto& one_rdm = active_one_rdm();
  const auto& two_rdm = active_two_rdm();

  Eigen::MatrixXd one_rdm_aa;
  Eigen::MatrixXd one_rdm_bb;
  Eigen::VectorXd two_rdm_ab;

  if (std::holds_alternative<SymmetryBlockedTensor<2, std::complex<double>>>(
          one_rdm) ||
      std::holds_alternative<SymmetryBlockedTensor<4, std::complex<double>>>(
          two_rdm)) {
    throw std::runtime_error("Complex entropy calculation not yet implemented");
  } else {
    const auto& one_sbt = std::get<SymmetryBlockedTensor<2, double>>(one_rdm);
    const auto& two_sbt = std::get<SymmetryBlockedTensor<4, double>>(two_rdm);
    one_rdm_aa = one_sbt.block({axes::alpha(), axes::alpha()});
    one_rdm_bb = one_sbt.block({axes::beta(), axes::beta()});
    two_rdm_ab = two_sbt.block(
        {axes::alpha(), axes::alpha(), axes::beta(), axes::beta()});
  }

  size_t norbs = static_cast<size_t>(one_rdm_aa.rows());

  // Lambda function to get the two-body RDM element
  auto get_active_two_rdm_element = [&two_rdm_ab, norbs](size_t i, size_t j,
                                                         size_t k, size_t l) {
    if (i >= norbs || j >= norbs || k >= norbs || l >= norbs) {
      throw std::out_of_range("Index out of bounds for two-body RDM");
    }
    size_t norbs2 = norbs * norbs;
    return two_rdm_ab(static_cast<Eigen::Index>(i * norbs * norbs2 +
                                                j * norbs2 + k * norbs + l));
  };

  // Source: Boguslawski & Tecmer (2015). doi:10.1002/qua.24832
  Eigen::VectorXd s1_entropies = Eigen::VectorXd::Zero(norbs);
  for (std::size_t i = 0; i < norbs; ++i) {
    s1_entropies(i) =
        detail::single_orbital_entropy(one_rdm_aa(i, i), one_rdm_bb(i, i),
                                       get_active_two_rdm_element(i, i, i, i));
  }
  // Cache the result
  _entropies.single_orbital = s1_entropies;
  return s1_entropies;
}

bool WavefunctionContainer::has_single_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  return _entropies.single_orbital.has_value() ||
         (has_one_rdm_spin_dependent() && has_two_rdm_spin_dependent());
}

bool WavefunctionContainer::has_mutual_information() const {
  QDK_LOG_TRACE_ENTERING();
  // Available directly, or derivable from s1 + s2
  return _entropies.mutual_information.has_value() ||
         (_entropies.two_orbital.has_value() && has_single_orbital_entropies());
}

bool WavefunctionContainer::has_two_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  // Available directly, or derivable from s1 + mut inf
  return _entropies.two_orbital.has_value() ||
         (_entropies.mutual_information.has_value() &&
          has_single_orbital_entropies());
}

Eigen::MatrixXd WavefunctionContainer::get_two_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  if (_entropies.two_orbital) {
    return *_entropies.two_orbital;
  }
  // Derive from s1 and mutual information: s2_{ij} = s1_i + s1_j - I_{ij}
  if (_entropies.mutual_information && has_single_orbital_entropies()) {
    Eigen::VectorXd s1 = get_single_orbital_entropies();
    const Eigen::MatrixXd& mi = *_entropies.mutual_information;
    Eigen::Index norbs = s1.size();
    Eigen::MatrixXd s2 = Eigen::MatrixXd::Zero(norbs, norbs);
    for (Eigen::Index i = 0; i < norbs; ++i) {
      for (Eigen::Index j = i + 1; j < norbs; ++j) {
        s2(i, j) = s1(i) + s1(j) - mi(i, j);
        s2(j, i) = s2(i, j);
      }
    }
    _entropies.two_orbital = s2;
    return s2;
  }
  throw std::runtime_error(
      "Two-orbital entropies are not available. Provide them at construction "
      "time, or provide both single-orbital entropies (or RDMs) and mutual "
      "information.");
}

Eigen::MatrixXd WavefunctionContainer::get_mutual_information() const {
  QDK_LOG_TRACE_ENTERING();
  if (_entropies.mutual_information) {
    return *_entropies.mutual_information;
  }
  // Derive from s1 and s2: I_{ij} = s1_i + s1_j - s2_{ij}
  if (_entropies.two_orbital && has_single_orbital_entropies()) {
    Eigen::VectorXd s1 = get_single_orbital_entropies();
    const Eigen::MatrixXd& s2 = *_entropies.two_orbital;
    Eigen::Index norbs = s1.size();
    Eigen::MatrixXd mi = Eigen::MatrixXd::Zero(norbs, norbs);
    for (Eigen::Index i = 0; i < norbs; ++i) {
      for (Eigen::Index j = i + 1; j < norbs; ++j) {
        mi(i, j) = s1(i) + s1(j) - s2(i, j);
        mi(j, i) = mi(i, j);
      }
    }
    _entropies.mutual_information = mi;
    return mi;
  }
  throw std::runtime_error(
      "Mutual information is not available. Provide it at construction time, "
      "or provide both single-orbital entropies (or RDMs) and two-orbital "
      "entropies.");
}

namespace detail {
struct SSquaredRdmBlocks {
  const Eigen::MatrixXd& one_aa;
  const Eigen::MatrixXd& one_bb;
  const Eigen::VectorXd& two_aaaa;
  const Eigen::VectorXd& two_aabb;
  const Eigen::VectorXd& two_bbbb;
  std::size_t norbs;
};

SSquaredRdmBlocks s_squared_rdm_blocks(
    const SymmetryBlockedTensorVariant<2>& one_rdm,
    const SymmetryBlockedTensorVariant<4>& two_rdm) {
  if (std::holds_alternative<SymmetryBlockedTensor<2, std::complex<double>>>(
          one_rdm) ||
      std::holds_alternative<SymmetryBlockedTensor<4, std::complex<double>>>(
          two_rdm)) {
    throw std::runtime_error("Complex <S^2> calculation not yet implemented");
  }

  const auto& one = std::get<SymmetryBlockedTensor<2, double>>(one_rdm);
  const auto& two = std::get<SymmetryBlockedTensor<4, double>>(two_rdm);
  const auto alpha = axes::alpha();
  const auto beta = axes::beta();
  const SymmetryBlockedTensor<2, double>::Labels aa{alpha, alpha};
  const SymmetryBlockedTensor<2, double>::Labels bb{beta, beta};
  const SymmetryBlockedTensor<4, double>::Labels aaaa{alpha, alpha, alpha,
                                                      alpha};
  const SymmetryBlockedTensor<4, double>::Labels aabb{alpha, alpha, beta, beta};
  const SymmetryBlockedTensor<4, double>::Labels bbbb{beta, beta, beta, beta};

  if (!one.has_block(aa) || !one.has_block(bb) || !two.has_block(aaaa) ||
      !two.has_block(aabb) || !two.has_block(bbbb)) {
    throw std::runtime_error(
        "Computing <S^2> requires the aa and bb 1-RDM blocks and the aaaa, "
        "aabb, and bbbb 2-RDM blocks");
  }

  const std::size_t norbs = one.extents()[0].at(alpha);
  const auto extents_match = [&](const auto& tensor) {
    return std::all_of(tensor.extents().begin(), tensor.extents().end(),
                       [&](const auto& extents) {
                         return extents.at(alpha) == norbs &&
                                extents.at(beta) == norbs;
                       });
  };
  if (!extents_match(one) || !extents_match(two)) {
    throw std::runtime_error(
        "Computing <S^2> requires matching alpha and beta 1-RDM and 2-RDM "
        "extents");
  }

  return {one.block(aa),   one.block(bb),   two.block(aaaa),
          two.block(aabb), two.block(bbbb), norbs};
}
}  // namespace detail

double WavefunctionContainer::compute_s_squared() const {
  QDK_LOG_TRACE_ENTERING();

  // <S^2> = 3/4 * Tr(gamma^a + gamma^b)
  //       - sum_{ij} Gamma^{aabb}(i,j,j,i)
  //       - 1/4 * sum_{ij} Gamma^{aaaa}(i,j,j,i)
  //       - 1/4 * sum_{ij} Gamma^{bbbb}(i,j,j,i)
  //       - 1/2 * sum_{ij} Gamma^{aabb}(i,i,j,j)
  //
  // Uses QDK convention: Gamma(p,q,r,s) = <a†_p a†_r a_s a_q>
  // Flat index: p*n^3 + q*n^2 + r*n + s

  if (get_orbitals()->is_unrestricted()) {
    throw std::runtime_error(
        "Computing <S^2> for unrestricted orbitals is not supported because "
        "the alpha and beta molecular orbitals do not share a common spatial "
        "basis");
  }

  const SymmetryBlockedTensorVariant<2>* one_rdm;
  const SymmetryBlockedTensorVariant<4>* two_rdm;
  try {
    one_rdm = &active_one_rdm();
    two_rdm = &active_two_rdm();
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(
        "Cannot compute <S^2>: spin-resolved active-space 1- and 2-RDMs are "
        "required (" +
        std::string(error.what()) + ")");
  }

  const auto rdms = detail::s_squared_rdm_blocks(*one_rdm, *two_rdm);
  const std::size_t norbs2 = rdms.norbs * rdms.norbs;
  const std::size_t norbs3 = norbs2 * rdms.norbs;
  double aaaa_ijji = 0.0;
  double aabb_ijji = 0.0;
  double aabb_iijj = 0.0;
  double bbbb_ijji = 0.0;
  for (std::size_t i = 0; i < rdms.norbs; ++i) {
    for (std::size_t j = 0; j < rdms.norbs; ++j) {
      const auto ijji = static_cast<Eigen::Index>(i * norbs3 + j * norbs2 +
                                                  j * rdms.norbs + i);
      const auto iijj = static_cast<Eigen::Index>(i * norbs3 + i * norbs2 +
                                                  j * rdms.norbs + j);
      aaaa_ijji += rdms.two_aaaa(ijji);
      aabb_ijji += rdms.two_aabb(ijji);
      aabb_iijj += rdms.two_aabb(iijj);
      bbbb_ijji += rdms.two_bbbb(ijji);
    }
  }

  return 0.75 * (rdms.one_aa.trace() + rdms.one_bb.trace()) - aabb_ijji -
         0.25 * (aaaa_ijji + bbbb_ijji) - 0.5 * aabb_iijj;
}

void WavefunctionContainer::_validate_rdms_sizes() const {
  const auto orbitals = get_orbitals();
  if (!orbitals) {
    throw std::invalid_argument(
        "Wavefunction RDM validation requires an orbital basis.");
  }

  const std::size_t n =
      spin_channel_indices(orbitals->active_indices(), axes::alpha()).size();
  if (n > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::invalid_argument("Active orbital count exceeds Eigen limits.");
  }
  if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
    throw std::invalid_argument("Active orbital count is too large to validate.");
  }
  const std::size_t n_squared = n * n;
  if (n_squared != 0 &&
      n_squared > std::numeric_limits<std::size_t>::max() / n_squared) {
    throw std::invalid_argument("Active orbital count is too large to validate.");
  }
  const std::size_t n_fourth = n_squared * n_squared;
  const auto eigen_n = static_cast<Eigen::Index>(n);

  const auto matrix_matches = [eigen_n](const MatrixVariant& matrix) {
    return std::visit(
        [eigen_n](const auto& value) {
          return value.rows() == eigen_n && value.cols() == eigen_n;
        },
        matrix);
  };
  const auto tensor_extents_match = [n](const auto& tensor) {
    for (const auto& axis_extents : tensor.extents()) {
      std::size_t total = 0;
      for (const auto& [label, extent] : axis_extents) {
        (void) label;
        if (extent > n - total) {
          return false;
        }
        total += extent;
      }
      if (total != n) {
        return false;
      }
    }
    return true;
  };

  if (_one_rdm_spin_traced &&
      !matrix_matches(*_one_rdm_spin_traced)) {
    throw std::invalid_argument(
        "Spin-traced 1-RDM dimensions must match the active orbital count.");
  }
  if (_two_rdm_spin_traced) {
    const auto size = std::visit(
        [](const auto& value) { return static_cast<std::size_t>(value.size()); },
        *_two_rdm_spin_traced);
    if (size != n_fourth) {
      throw std::invalid_argument(
          "Spin-traced 2-RDM size must equal the fourth power of the active "
          "orbital count.");
    }
  }
  if (_active_one_rdm &&
      !std::visit(tensor_extents_match, *_active_one_rdm)) {
    throw std::invalid_argument(
        "Active spin-dependent 1-RDM dimensions must match the active orbital "
        "count.");
  }
  if (_active_two_rdm &&
      !std::visit(tensor_extents_match, *_active_two_rdm)) {
    throw std::invalid_argument(
        "Active spin-dependent 2-RDM dimensions must match the active orbital "
        "count.");
  }

  if (_entropies.single_orbital &&
      _entropies.single_orbital->size() != eigen_n) {
    throw std::invalid_argument(
        "Single-orbital entropy size must match the active orbital count.");
  }
  if (_entropies.two_orbital &&
      (_entropies.two_orbital->rows() != eigen_n ||
       _entropies.two_orbital->cols() != eigen_n)) {
    throw std::invalid_argument(
        "Two-orbital entropy dimensions must match the active orbital count.");
  }
  if (_entropies.mutual_information &&
      (_entropies.mutual_information->rows() != eigen_n ||
       _entropies.mutual_information->cols() != eigen_n)) {
    throw std::invalid_argument(
        "Mutual-information dimensions must match the active orbital count.");
  }
}

void WavefunctionContainer::_clear_rdms() const {
  QDK_LOG_TRACE_ENTERING();
  _one_rdm_spin_traced.reset();
  _two_rdm_spin_traced.reset();
  _active_one_rdm.reset();
  _active_two_rdm.reset();
}

void WavefunctionContainer::_serialize_rdms_to_json(nlohmann::json& j) const {
  if (!_one_rdm_spin_traced && !_two_rdm_spin_traced && !_active_one_rdm &&
      !_active_two_rdm) {
    return;
  }
  nlohmann::json rdms;
  if (_one_rdm_spin_traced) {
    const bool complex =
        detail::is_matrix_variant_complex(*_one_rdm_spin_traced);
    rdms["is_one_rdm_spin_traced_complex"] = complex;
    rdms["one_rdm_spin_traced"] =
        matrix_variant_to_json(*_one_rdm_spin_traced, complex);
  }
  if (_two_rdm_spin_traced) {
    const bool complex =
        detail::is_vector_variant_complex(*_two_rdm_spin_traced);
    rdms["is_two_rdm_spin_traced_complex"] = complex;
    rdms["two_rdm_spin_traced"] =
        vector_variant_to_json(*_two_rdm_spin_traced, complex);
  }
  if (_active_one_rdm) {
    rdms["active_one_rdm"] = std::visit(
        [](const auto& tensor) { return tensor.to_json(); }, *_active_one_rdm);
  }
  if (_active_two_rdm) {
    rdms["active_two_rdm"] = std::visit(
        [](const auto& tensor) { return tensor.to_json(); }, *_active_two_rdm);
  }
  j["rdms"] = std::move(rdms);
}

void WavefunctionContainer::_deserialize_rdms_from_json(
    const nlohmann::json& j) {
  _clear_rdms();
  if (!j.contains("rdms")) return;
  const auto& rdms = j.at("rdms");
  if (!rdms.is_object()) {
    throw std::invalid_argument("Stored RDMs must be a JSON object.");
  }
  if (rdms.contains("one_rdm_spin_traced")) {
    _one_rdm_spin_traced =
        std::make_shared<MatrixVariant>(json_to_matrix_variant(
            rdms.at("one_rdm_spin_traced"),
            rdms.value("is_one_rdm_spin_traced_complex", false)));
  }
  if (rdms.contains("two_rdm_spin_traced")) {
    _two_rdm_spin_traced =
        std::make_shared<VectorVariant>(json_to_vector_variant(
            rdms.at("two_rdm_spin_traced"),
            rdms.value("is_two_rdm_spin_traced_complex", false)));
  }
  if (rdms.contains("active_one_rdm")) {
    const auto& tensor = rdms.at("active_one_rdm");
    if (tensor.at("scalar").get<std::string>() == "complex") {
      _active_one_rdm = std::make_shared<SymmetryBlockedTensorVariant<2>>(
          std::move(*SymmetryBlockedTensor<2, std::complex<double>>::from_json(
              tensor)));
    } else {
      _active_one_rdm = std::make_shared<SymmetryBlockedTensorVariant<2>>(
          std::move(*SymmetryBlockedTensor<2>::from_json(tensor)));
    }
  }
  if (rdms.contains("active_two_rdm")) {
    const auto& tensor = rdms.at("active_two_rdm");
    if (tensor.at("scalar").get<std::string>() == "complex") {
      _active_two_rdm = std::make_shared<SymmetryBlockedTensorVariant<4>>(
          std::move(*SymmetryBlockedTensor<4, std::complex<double>>::from_json(
              tensor)));
    } else {
      _active_two_rdm = std::make_shared<SymmetryBlockedTensorVariant<4>>(
          std::move(*SymmetryBlockedTensor<4>::from_json(tensor)));
    }
  }
  _validate_rdms_sizes();
}

void WavefunctionContainer::_serialize_rdms_to_hdf5(H5::Group& group) const {
  if (!_one_rdm_spin_traced && !_two_rdm_spin_traced && !_active_one_rdm &&
      !_active_two_rdm) {
    return;
  }
  auto rdms = group.createGroup("rdms");
  if (_one_rdm_spin_traced) {
    save_matrix_variant_to_group_with_complex_attr(
        _one_rdm_spin_traced, rdms, "one_rdm_spin_traced",
        "is_one_rdm_spin_traced_complex");
  }
  if (_two_rdm_spin_traced) {
    save_vector_variant_to_group_with_complex_attr(
        _two_rdm_spin_traced, rdms, "two_rdm_spin_traced",
        "is_two_rdm_spin_traced_complex");
  }
  if (_active_one_rdm) {
    auto tensor = rdms.createGroup("active_one_rdm");
    hbool_t complex = _active_one_rdm->index() == 1 ? 1 : 0;
    tensor
        .createAttribute("is_complex", H5::PredType::NATIVE_HBOOL,
                         H5::DataSpace(H5S_SCALAR))
        .write(H5::PredType::NATIVE_HBOOL, &complex);
    std::visit([&](const auto& value) { value.to_hdf5(tensor); },
               *_active_one_rdm);
  }
  if (_active_two_rdm) {
    auto tensor = rdms.createGroup("active_two_rdm");
    hbool_t complex = _active_two_rdm->index() == 1 ? 1 : 0;
    tensor
        .createAttribute("is_complex", H5::PredType::NATIVE_HBOOL,
                         H5::DataSpace(H5S_SCALAR))
        .write(H5::PredType::NATIVE_HBOOL, &complex);
    std::visit([&](const auto& value) { value.to_hdf5(tensor); },
               *_active_two_rdm);
  }
}

void WavefunctionContainer::_deserialize_rdms_from_hdf5(H5::Group& group) {
  _clear_rdms();
  if (!group.nameExists("rdms")) return;
  auto rdms = group.openGroup("rdms");
  if (rdms.nameExists("one_rdm_spin_traced")) {
    hbool_t complex = 0;
    if (rdms.attrExists("is_one_rdm_spin_traced_complex")) {
      rdms.openAttribute("is_one_rdm_spin_traced_complex")
          .read(H5::PredType::NATIVE_HBOOL, &complex);
    }
    _one_rdm_spin_traced =
        std::make_shared<MatrixVariant>(load_matrix_variant_from_group(
            rdms, "one_rdm_spin_traced", complex != 0));
  }
  if (rdms.nameExists("two_rdm_spin_traced")) {
    hbool_t complex = 0;
    if (rdms.attrExists("is_two_rdm_spin_traced_complex")) {
      rdms.openAttribute("is_two_rdm_spin_traced_complex")
          .read(H5::PredType::NATIVE_HBOOL, &complex);
    }
    _two_rdm_spin_traced =
        std::make_shared<VectorVariant>(load_vector_variant_from_group(
            rdms, "two_rdm_spin_traced", complex != 0));
  }
  if (rdms.nameExists("active_one_rdm")) {
    auto tensor = rdms.openGroup("active_one_rdm");
    hbool_t complex = 0;
    tensor.openAttribute("is_complex")
        .read(H5::PredType::NATIVE_HBOOL, &complex);
    if (complex) {
      _active_one_rdm = std::make_shared<SymmetryBlockedTensorVariant<2>>(
          std::move(*SymmetryBlockedTensor<2, std::complex<double>>::from_hdf5(
              tensor)));
    } else {
      _active_one_rdm = std::make_shared<SymmetryBlockedTensorVariant<2>>(
          std::move(*SymmetryBlockedTensor<2>::from_hdf5(tensor)));
    }
  }
  if (rdms.nameExists("active_two_rdm")) {
    auto tensor = rdms.openGroup("active_two_rdm");
    hbool_t complex = 0;
    tensor.openAttribute("is_complex")
        .read(H5::PredType::NATIVE_HBOOL, &complex);
    if (complex) {
      _active_two_rdm = std::make_shared<SymmetryBlockedTensorVariant<4>>(
          std::move(*SymmetryBlockedTensor<4, std::complex<double>>::from_hdf5(
              tensor)));
    } else {
      _active_two_rdm = std::make_shared<SymmetryBlockedTensorVariant<4>>(
          std::move(*SymmetryBlockedTensor<4>::from_hdf5(tensor)));
    }
  }
  _validate_rdms_sizes();
}

namespace {

using RowMajorMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Entropy matrices are stored row-major with explicit dimensions.
void entropy_matrix_to_json(nlohmann::json& j, const std::string& key,
                            const Eigen::MatrixXd& matrix) {
  j[key + "_rows"] = matrix.rows();
  j[key + "_cols"] = matrix.cols();
  std::vector<double> data(matrix.size());
  Eigen::Map<RowMajorMatrix>(data.data(), matrix.rows(), matrix.cols()) =
      matrix;
  j[key] = data;
}

std::optional<Eigen::MatrixXd> entropy_matrix_from_json(
    const nlohmann::json& j, const std::string& key) {
  if (!j.contains(key)) return std::nullopt;
  std::vector<double> data = j.at(key);
  const auto rows = j.value(key + "_rows", static_cast<Eigen::Index>(0));
  const auto cols = j.value(key + "_cols", static_cast<Eigen::Index>(0));
  // An empty matrix (a zero dimension and no data) is valid.
  const bool matches =
      rows >= 0 && cols >= 0 &&
      (rows == 0 ? data.empty()
                 : data.size() / static_cast<std::size_t>(rows) ==
                           static_cast<std::size_t>(cols) &&
                       data.size() % static_cast<std::size_t>(rows) == 0);
  if (!matches) {
    throw std::runtime_error("Serialized " + key +
                             " dimensions do not match its data.");
  }
  return Eigen::MatrixXd(Eigen::Map<RowMajorMatrix>(data.data(), rows, cols));
}

void entropy_matrix_to_hdf5(H5::Group& group, const std::string& name,
                            const Eigen::MatrixXd& matrix) {
  hsize_t dims[2] = {static_cast<hsize_t>(matrix.rows()),
                     static_cast<hsize_t>(matrix.cols())};
  H5::DataSpace space(2, dims);
  H5::DataSet dataset =
      group.createDataSet(name, H5::PredType::NATIVE_DOUBLE, space);
  // Eigen is column-major; transpose to row-major for HDF5
  const RowMajorMatrix row_major = matrix;
  dataset.write(row_major.data(), H5::PredType::NATIVE_DOUBLE);
}

std::optional<Eigen::MatrixXd> entropy_matrix_from_hdf5(
    H5::Group& group, const std::string& name) {
  if (!group.nameExists(name)) return std::nullopt;
  H5::DataSet dataset = group.openDataSet(name);
  H5::DataSpace space = dataset.getSpace();
  if (space.getSimpleExtentNdims() != 2) {
    throw std::runtime_error("Serialized " + name +
                             " must be a two-dimensional dataset.");
  }
  hsize_t dims[2];
  space.getSimpleExtentDims(dims);
  RowMajorMatrix row_major(dims[0], dims[1]);
  dataset.read(row_major.data(), H5::PredType::NATIVE_DOUBLE);
  return Eigen::MatrixXd(row_major);
}

}  // namespace

void WavefunctionContainer::_serialize_entropies_to_json(
    nlohmann::json& j) const {
  QDK_LOG_TRACE_ENTERING();

  if (_entropies.single_orbital) {
    j["single_orbital_entropies"] = std::vector<double>(
        _entropies.single_orbital->data(),
        _entropies.single_orbital->data() + _entropies.single_orbital->size());
  }
  if (_entropies.mutual_information) {
    entropy_matrix_to_json(j, "mutual_information",
                           *_entropies.mutual_information);
  }
  if (_entropies.two_orbital) {
    entropy_matrix_to_json(j, "two_orbital_entropies", *_entropies.two_orbital);
  }
}

std::unique_ptr<WavefunctionContainer> WavefunctionContainer::from_json(
    const nlohmann::json& j) {
  QDK_LOG_TRACE_ENTERING();

  try {
    // Check version first
    if (!j.contains("version")) {
      throw std::runtime_error("Invalid JSON: missing version field");
    }
    validate_serialization_version(SERIALIZATION_VERSION, j["version"]);

    // Load wavefunction type
    WavefunctionType type = WavefunctionType::SelfDual;
    if (j.contains("wavefunction_type")) {
      std::string type_str = j["wavefunction_type"];
      type = (type_str == "self_dual") ? WavefunctionType::SelfDual
                                       : WavefunctionType::NotSelfDual;
    }

    // Load container type
    if (!j.contains("container_type")) {
      throw std::runtime_error("JSON missing 'container_type' field");
    }
    std::string container_type = j["container_type"];

    // Load coefficients if they exist
    VectorVariant coefficients;
    if (j.contains("coefficients")) {
      bool is_complex = j.value("is_complex", false);
      const auto& coeffs_json = j["coefficients"];

      if (is_complex) {
        if (!coeffs_json.is_array() || coeffs_json.empty() ||
            !coeffs_json[0].is_array()) {
          throw std::runtime_error(
              "Invalid complex coefficient format: expected array of [real, "
              "imag] pairs");
        }
        Eigen::VectorXcd coeffs_complex(coeffs_json.size());
        for (size_t i = 0; i < coeffs_json.size(); ++i) {
          if (coeffs_json[i].size() != 2) {
            throw std::runtime_error(
                "Invalid complex coefficient format: expected [real, imag] "
                "pairs");
          }
          coeffs_complex(i) =
              std::complex<double>(coeffs_json[i][0], coeffs_json[i][1]);
        }
        coefficients = coeffs_complex;
      } else {
        std::vector<double> coeff_data = coeffs_json;
        Eigen::VectorXd coeffs_real =
            Eigen::Map<Eigen::VectorXd>(coeff_data.data(), coeff_data.size());
        coefficients = coeffs_real;
      }
    }

    // Load configuration set (delegates to ConfigurationSet deserialization)
    DeterminantVector determinants;
    std::shared_ptr<Orbitals> orbitals;
    std::string sector = Wavefunction::DEFAULT_SECTOR;
    if (j.contains("configuration_set")) {
      auto config_set = ConfigurationSet::from_json(j["configuration_set"]);
      determinants = config_set.get_configurations();
      orbitals = config_set.get_orbitals();
      if (!config_set.sector_layout().empty()) {
        sector = config_set.sector_layout().front().first;
      }
    } else {
      determinants = {};
      orbitals = nullptr;
    }

    // Load entropies if available
    OrbitalEntropies entropies;
    if (j.contains("single_orbital_entropies")) {
      std::vector<double> soe_data = j["single_orbital_entropies"];
      entropies.single_orbital =
          Eigen::Map<Eigen::VectorXd>(soe_data.data(), soe_data.size());
    }
    entropies.mutual_information =
        entropy_matrix_from_json(j, "mutual_information");
    entropies.two_orbital =
        entropy_matrix_from_json(j, "two_orbital_entropies");

    // Legacy container_type values "cas" and "sci" are accepted here to
    // support forward-looking back-compat: once the deferred 0.1.0 reader is
    // implemented (bypassing the version gate above), existing cas/sci files
    // will load through this path without additional changes.
    if (container_type == "state_vector" || container_type == "cas" ||
        container_type == "sci" || container_type == "sd") {
      auto result = std::make_unique<StateVectorContainer>(
          coefficients, determinants, orbitals, std::nullopt, std::nullopt,
          sector, entropies, type);
      result->_deserialize_rdms_from_json(j);
      return result;
    } else {
      throw std::runtime_error(
          "Unrecognized container_type '" + container_type +
          "' in WavefunctionContainer::from_json. Expected 'state_vector', "
          "'cas', 'sci', or 'sd'.");
    }
  } catch (const std::exception& e) {
    throw std::runtime_error("JSON error: " + std::string(e.what()));
  }
}

WavefunctionType WavefunctionContainer::get_type() const {
  QDK_LOG_TRACE_ENTERING();
  return _type;
}

namespace detail {
constexpr const char* kNotDeterminantExpansionMessage =
    "This wavefunction container is not a determinant/coefficient expansion, "
    "so determinant and coefficient accessors are not available.";
}  // namespace detail

const ContainerTypes::VectorVariant& WavefunctionContainer::get_coefficients()
    const {
  QDK_LOG_TRACE_ENTERING();
  throw std::runtime_error(detail::kNotDeterminantExpansionMessage);
}

ContainerTypes::ScalarVariant WavefunctionContainer::get_coefficient(
    const Configuration&) const {
  QDK_LOG_TRACE_ENTERING();
  throw std::runtime_error(detail::kNotDeterminantExpansionMessage);
}

const ContainerTypes::DeterminantVector&
WavefunctionContainer::get_active_determinants() const {
  QDK_LOG_TRACE_ENTERING();
  throw std::runtime_error(detail::kNotDeterminantExpansionMessage);
}

size_t WavefunctionContainer::size() const {
  QDK_LOG_TRACE_ENTERING();
  throw std::runtime_error(detail::kNotDeterminantExpansionMessage);
}

// Wavefunction implementations
Wavefunction::Wavefunction(std::unique_ptr<WavefunctionContainer> container)
    : _container(std::move(container)) {
  QDK_LOG_TRACE_ENTERING();
}

// Copy constructor
Wavefunction::Wavefunction(const Wavefunction& other)
    : _container(other._container->clone()) {
  QDK_LOG_TRACE_ENTERING();
}

// Copy assignment operator
Wavefunction& Wavefunction::operator=(const Wavefunction& other) {
  QDK_LOG_TRACE_ENTERING();
  if (this != &other) {
    _container = other._container->clone();
  }
  return *this;
}

std::vector<std::string> Wavefunction::sectors() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->sectors();
}

bool Wavefunction::has_sector(const std::string& name) const {
  QDK_LOG_TRACE_ENTERING();
  auto names = _container->sectors();
  return std::find(names.begin(), names.end(), name) != names.end();
}

std::shared_ptr<const Orbitals> Wavefunction::sector_basis(
    const std::string& name) const {
  QDK_LOG_TRACE_ENTERING();
  return _container->sector_basis(name);
}

std::shared_ptr<const SymmetryProduct> Wavefunction::sector_symmetries(
    const std::string& name) const {
  QDK_LOG_TRACE_ENTERING();
  return sector_basis(name)->symmetries();
}

std::shared_ptr<Orbitals> Wavefunction::get_orbitals() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_orbitals();
}

std::string Wavefunction::get_container_type() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_container_type();
}

std::shared_ptr<const SymmetryBlockedScalar<std::size_t>>
Wavefunction::total_num_particles() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->total_num_particles();
}

std::shared_ptr<const SymmetryBlockedScalar<std::size_t>>
Wavefunction::active_num_particles() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_num_particles();
}

std::shared_ptr<const SymmetryBlockedTensor<1>>
Wavefunction::total_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->total_orbital_occupations();
}

std::shared_ptr<const SymmetryBlockedTensor<1>>
Wavefunction::active_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_orbital_occupations();
}

std::pair<size_t, size_t> Wavefunction::get_total_num_electrons() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_total_num_electrons();
}

std::pair<size_t, size_t> Wavefunction::get_active_num_electrons() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_num_electrons();
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
Wavefunction::get_total_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_total_orbital_occupations();
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
Wavefunction::get_active_orbital_occupations() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_orbital_occupations();
}

Wavefunction::ScalarVariant Wavefunction::get_coefficient(
    const Configuration& det) const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_coefficient(det);
}

const Wavefunction::VectorVariant& Wavefunction::get_coefficients() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_coefficients();
}

const Wavefunction::DeterminantVector& Wavefunction::get_active_determinants()
    const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_determinants();
}

Wavefunction::DeterminantVector Wavefunction::get_total_determinants() const {
  QDK_LOG_TRACE_ENTERING();
  const auto& active_dets = get_active_determinants();
  DeterminantVector total_dets;
  total_dets.reserve(active_dets.size());

  for (const auto& active_det : active_dets) {
    total_dets.push_back(get_total_determinant(active_det));
  }

  return total_dets;
}

Configuration Wavefunction::get_active_determinant(
    const Configuration& total_determinant) const {
  QDK_LOG_TRACE_ENTERING();
  auto orbitals = get_orbitals();

  if (!orbitals->has_active_space()) {
    // If no active space is defined, return the total determinant as-is
    return total_determinant;
  }

  const auto active_indices =
      spin_channel_indices(orbitals->active_indices(), axes::alpha());

  if (active_indices.empty()) {
    // Empty active space - return empty configuration
    return Configuration::from_spin_half_string("");
  }

  const std::string total_str = total_determinant.to_string();
  std::string active_str;
  active_str.reserve(active_indices.size());

  // Extract only the active space orbitals
  for (size_t idx : active_indices) {
    if (idx < total_str.length()) {
      active_str += total_str[idx];
    } else {
      active_str += '0';  // Pad with unoccupied if needed
    }
  }

  return Configuration::from_spin_half_string(active_str);
}

Configuration Wavefunction::get_total_determinant(
    const Configuration& active_determinant) const {
  QDK_LOG_TRACE_ENTERING();
  auto orbitals = get_orbitals();

  if (!orbitals->has_active_space()) {
    // If no active space is defined, return the active determinant as-is
    return active_determinant;
  }

  const auto inactive_indices =
      spin_channel_indices(orbitals->inactive_indices(), axes::alpha());
  const auto active_indices =
      spin_channel_indices(orbitals->active_indices(), axes::alpha());
  auto [alpha_virtual, beta_virtual] = orbitals->get_virtual_space_indices();

  const auto& virtual_indices = alpha_virtual;

  size_t num_molecular_orbitals = orbitals->get_num_molecular_orbitals();
  std::string total_str(num_molecular_orbitals, '0');

  // Fill inactive orbitals as doubly occupied
  for (size_t idx : inactive_indices) {
    if (idx < num_molecular_orbitals) {
      total_str[idx] = '2';
    }
  }

  // Fill active orbitals from the active determinant
  const std::string active_str = active_determinant.to_string();
  for (size_t i = 0; i < active_indices.size() && i < active_str.length();
       ++i) {
    size_t idx = active_indices[i];
    if (idx < num_molecular_orbitals) {
      total_str[idx] = active_str[i];
    }
  }

  return Configuration::from_spin_half_string(total_str);
}

size_t Wavefunction::size() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->size();
}

std::pair<Wavefunction::DeterminantVector, Wavefunction::VectorVariant>
Wavefunction::get_top_determinants(
    std::optional<size_t> max_determinants) const {
  QDK_LOG_TRACE_ENTERING();
  const auto& determinants = get_active_determinants();
  const auto& coeffs = get_coefficients();

  // Create indices and sort by coefficient magnitude
  std::vector<size_t> indices(determinants.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::visit(
      [&indices](const auto& vec) {
        std::sort(indices.begin(), indices.end(), [&vec](size_t i1, size_t i2) {
          return std::abs(vec[i1]) > std::abs(vec[i2]);
        });
      },
      coeffs);

  // Determine how many determinants to return
  size_t n = determinants.size();
  if (max_determinants.has_value()) {
    n = std::min(max_determinants.value(), n);
  }

  // Build result as pair of vectors preserving the original coefficient type
  std::vector<Configuration> configs;
  configs.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    configs.push_back(determinants[indices[i]]);
  }

  auto coeff_vec = std::visit(
      [&indices, n](const auto& vec) -> VectorVariant {
        using VecType = std::decay_t<decltype(vec)>;
        VecType result(static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
          result[static_cast<Eigen::Index>(i)] = vec[indices[i]];
        }
        return result;
      },
      coeffs);

  return {std::move(configs), std::move(coeff_vec)};
}

std::shared_ptr<Wavefunction> Wavefunction::truncate(
    std::optional<size_t> max_determinants) const {
  QDK_LOG_TRACE_ENTERING();

  // Get top determinants (sorted by absolute coefficient value)
  auto [top_configs, top_coeffs] = get_top_determinants(max_determinants);

  // Renormalize coefficients
  auto normalized_coeffs = std::visit(
      [](const auto& vec) -> VectorVariant {
        using VecType = std::decay_t<decltype(vec)>;
        double norm_val = vec.norm();
        if (norm_val > 0.0) {
          return VecType(vec / norm_val);
        }
        return vec;
      },
      top_coeffs);

  // Create new wavefunction with a StateVectorContainer, preserving the
  // source wavefunction's sector.
  const auto sector_names = sectors();
  const std::string sector = sector_names.empty()
                                 ? std::string(Wavefunction::DEFAULT_SECTOR)
                                 : sector_names.front();
  return std::make_shared<Wavefunction>(std::make_unique<StateVectorContainer>(
      normalized_coeffs, top_configs, get_orbitals(), sector, get_type()));
}

double Wavefunction::norm() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->norm();
}

Wavefunction::ScalarVariant Wavefunction::overlap(
    const Wavefunction& other) const {
  QDK_LOG_TRACE_ENTERING();
  return _container->overlap(*other._container);
}

std::tuple<Wavefunction::MatrixVariant, Wavefunction::MatrixVariant>
Wavefunction::get_active_one_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_one_rdm_spin_dependent();
}

std::tuple<Wavefunction::VectorVariant, Wavefunction::VectorVariant,
           Wavefunction::VectorVariant>
Wavefunction::get_active_two_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_two_rdm_spin_dependent();
}

const Wavefunction::MatrixVariant&
Wavefunction::get_active_one_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_one_rdm_spin_traced();
}

const Wavefunction::VectorVariant&
Wavefunction::get_active_two_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_active_two_rdm_spin_traced();
}

const SymmetryBlockedTensorVariant<2>& Wavefunction::active_one_rdm() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_one_rdm();
}

Wavefunction::MatrixVariant Wavefunction::active_one_rdm_block(
    const SymmetryLabel& row, const SymmetryLabel& col) const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_one_rdm_block(row, col);
}

bool Wavefunction::has_active_one_rdm() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_active_one_rdm();
}

const SymmetryBlockedTensorVariant<4>& Wavefunction::active_two_rdm() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_two_rdm();
}

Wavefunction::VectorVariant Wavefunction::active_two_rdm_block(
    const SymmetryLabel& p, const SymmetryLabel& q, const SymmetryLabel& r,
    const SymmetryLabel& s) const {
  QDK_LOG_TRACE_ENTERING();
  return _container->active_two_rdm_block(p, q, r, s);
}

bool Wavefunction::has_active_two_rdm() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_active_two_rdm();
}

bool Wavefunction::has_single_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_single_orbital_entropies();
}

Eigen::VectorXd Wavefunction::get_single_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_single_orbital_entropies();
}

bool Wavefunction::has_two_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_two_orbital_entropies();
}

Eigen::MatrixXd Wavefunction::get_two_orbital_entropies() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_two_orbital_entropies();
}

bool Wavefunction::has_mutual_information() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_mutual_information();
}

Eigen::MatrixXd Wavefunction::get_mutual_information() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_mutual_information();
}

bool Wavefunction::has_one_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_one_rdm_spin_dependent();
}

bool Wavefunction::has_one_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_one_rdm_spin_traced();
}

bool Wavefunction::has_two_rdm_spin_dependent() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_two_rdm_spin_dependent();
}

bool Wavefunction::has_two_rdm_spin_traced() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->has_two_rdm_spin_traced();
}

double Wavefunction::compute_s_squared() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->compute_s_squared();
}

// Cache management
void Wavefunction::_clear_caches() const {
  QDK_LOG_TRACE_ENTERING();
  _container->clear_caches();
}

// Type access
WavefunctionType Wavefunction::get_type() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->get_type();
}

bool Wavefunction::is_complex() const {
  QDK_LOG_TRACE_ENTERING();
  return _container->is_complex();
}

nlohmann::json Wavefunction::to_json() const {
  QDK_LOG_TRACE_ENTERING();
  nlohmann::json j;

  // Store version first
  j["version"] = SERIALIZATION_VERSION;

  // Add container type identifier
  j["container_type"] = _container->get_container_type();

  // Delegate to container serialization (orbitals are included within the
  // container)
  j["container"] = _container->to_json();

  return j;
}

std::shared_ptr<Wavefunction> Wavefunction::from_json(const nlohmann::json& j) {
  QDK_LOG_TRACE_ENTERING();
  try {
    // Validate version first
    if (!j.contains("version")) {
      throw std::runtime_error("Invalid JSON: missing version field");
    }
    validate_serialization_version(SERIALIZATION_VERSION, j["version"]);

    // Load container type identifier
    if (!j.contains("container_type")) {
      throw std::runtime_error("JSON missing required 'container_type' field");
    }
    std::string container_type = j["container_type"];

    // Load container using factory method (orbitals are loaded internally by
    // the container)
    if (!j.contains("container")) {
      throw std::runtime_error("JSON missing required 'container' field");
    }

    // Dispatch to appropriate container implementation
    std::unique_ptr<WavefunctionContainer> container;
    if (container_type == "state_vector" || container_type == "cas" ||
        container_type == "sci" || container_type == "sd") {
      container = StateVectorContainer::from_json(j["container"]);
    } else if (container_type == "amplitude" ||
               container_type == "coupled_cluster" || container_type == "mp2") {
      container = AmplitudeContainer::from_json(j["container"]);
    } else if (container_type == "mps") {
      container = MPSContainer::from_json(j["container"]);
    } else {
      throw std::runtime_error("Unknown container type: " + container_type);
    }

    return std::make_shared<Wavefunction>(std::move(container));

  } catch (const std::exception& e) {
    throw std::runtime_error("Failed to parse Wavefunction from JSON: " +
                             std::string(e.what()));
  }
}

void Wavefunction::to_json_file(const std::string& filename) const {
  QDK_LOG_TRACE_ENTERING();
  if (filename.empty()) {
    throw std::invalid_argument("Filename cannot be empty");
  }
  DataTypeFilename::validate_write_suffix(filename,
                                          Wavefunction::data_type_name());
  _to_json_file(filename);
}

std::shared_ptr<Wavefunction> Wavefunction::from_json_file(
    const std::string& filename) {
  QDK_LOG_TRACE_ENTERING();
  if (filename.empty()) {
    throw std::invalid_argument("Filename cannot be empty");
  }
  DataTypeFilename::validate_read_suffix(filename,
                                         Wavefunction::data_type_name());
  return _from_json_file(filename);
}

void Wavefunction::to_hdf5(H5::Group& group) const {
  QDK_LOG_TRACE_ENTERING();
  try {
    H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);

    // Add version attribute
    H5::Attribute version_attr = group.createAttribute(
        "version", string_type, H5::DataSpace(H5S_SCALAR));
    std::string version_str(SERIALIZATION_VERSION);
    version_attr.write(string_type, version_str);
    version_attr.close();

    // Write container type identifier
    std::string container_type = _container->get_container_type();
    H5::Attribute type_attr = group.createAttribute(
        "container_type", string_type, H5::DataSpace(H5S_SCALAR));
    type_attr.write(string_type, container_type);

    // Delegate to container serialization (orbitals are included within the
    // container)
    H5::Group container_group = group.createGroup("container");
    _container->to_hdf5(container_group);

  } catch (const H5::Exception& e) {
    throw std::runtime_error("HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

std::shared_ptr<Wavefunction> Wavefunction::from_hdf5(H5::Group& group) {
  QDK_LOG_TRACE_ENTERING();
  try {
    // Check version first
    H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);
    H5::Attribute version_attr = group.openAttribute("version");
    std::string version;
    version_attr.read(string_type, version);
    validate_serialization_version(SERIALIZATION_VERSION, version);

    // Load container type and dispatch to appropriate container implementation
    if (!group.nameExists("container")) {
      throw std::runtime_error(
          "HDF5 group missing required 'container' subgroup");
    }

    H5::Group container_group = group.openGroup("container");

    // Read container type from the container group
    if (!container_group.attrExists("container_type")) {
      throw std::runtime_error(
          "Container group missing 'container_type' attribute");
    }

    H5::Attribute type_attr = container_group.openAttribute("container_type");
    std::string container_type;
    type_attr.read(string_type, container_type);

    // Dispatch to appropriate container implementation
    std::unique_ptr<WavefunctionContainer> container;
    if (container_type == "state_vector" || container_type == "cas" ||
        container_type == "sci" || container_type == "sd") {
      container = StateVectorContainer::from_hdf5(container_group);
    } else if (container_type == "amplitude" ||
               container_type == "coupled_cluster" || container_type == "mp2") {
      container = AmplitudeContainer::from_hdf5(container_group);
    } else if (container_type == "mps") {
      container = MPSContainer::from_hdf5(container_group);
    } else {
      throw std::runtime_error("Unknown container type: " + container_type);
    }

    return std::make_shared<Wavefunction>(std::move(container));
  } catch (const H5::Exception& e) {
    throw std::runtime_error("HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

void Wavefunction::to_hdf5_file(const std::string& filename) const {
  QDK_LOG_TRACE_ENTERING();
  if (filename.empty()) {
    throw std::invalid_argument("Filename cannot be empty");
  }
  DataTypeFilename::validate_write_suffix(filename,
                                          Wavefunction::data_type_name());
  _to_hdf5_file(filename);
}

std::shared_ptr<Wavefunction> Wavefunction::from_hdf5_file(
    const std::string& filename) {
  QDK_LOG_TRACE_ENTERING();
  if (filename.empty()) {
    throw std::invalid_argument("Filename cannot be empty");
  }
  DataTypeFilename::validate_read_suffix(filename,
                                         Wavefunction::data_type_name());
  return _from_hdf5_file(filename);
}

void Wavefunction::to_file(const std::string& filename,
                           const std::string& type) const {
  QDK_LOG_TRACE_ENTERING();
  if (type == "json") {
    to_json_file(filename);
  } else if (type == "hdf5") {
    to_hdf5_file(filename);
  } else {
    throw std::invalid_argument("Unsupported file type: " + type +
                                ". Supported types are: json, hdf5");
  }
}

std::shared_ptr<Wavefunction> Wavefunction::from_file(
    const std::string& filename, const std::string& type) {
  QDK_LOG_TRACE_ENTERING();
  if (type == "json") {
    return from_json_file(filename);
  } else if (type == "hdf5") {
    return from_hdf5_file(filename);
  } else {
    throw std::invalid_argument("Unsupported file type: " + type +
                                ". Supported types are: json, hdf5");
  }
}

void Wavefunction::_to_json_file(const std::string& filename) const {
  QDK_LOG_TRACE_ENTERING();
  std::ofstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("Cannot open file for writing: " + filename);
  }
  nlohmann::json j = to_json();
  file << j.dump(2);  // Pretty print with 2-space indentation
  file.close();
}

void WavefunctionContainer::to_hdf5(H5::Group& group) const {
  QDK_LOG_TRACE_ENTERING();

  try {
    H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);

    // Add version attribute
    H5::Attribute version_attr = group.createAttribute(
        "version", string_type, H5::DataSpace(H5S_SCALAR));
    std::string version_str(SERIALIZATION_VERSION);
    version_attr.write(string_type, version_str);
    version_attr.close();

    // Store container type
    std::string container_type = get_container_type();
    H5::Attribute type_attr = group.createAttribute(
        "container_type", string_type, H5::DataSpace(H5S_SCALAR));
    type_attr.write(string_type, container_type);

    // Store wavefunction type
    std::string wf_type =
        (_type == WavefunctionType::SelfDual) ? "self_dual" : "not_self_dual";
    H5::Attribute wf_type_attr = group.createAttribute(
        "wavefunction_type", string_type, H5::DataSpace(H5S_SCALAR));
    wf_type_attr.write(string_type, wf_type);

    // Store restrictedness flag
    bool is_restricted = get_orbitals()->is_restricted();
    H5::Attribute restricted_attr = group.createAttribute(
        "is_restricted", H5::PredType::NATIVE_HBOOL, H5::DataSpace(H5S_SCALAR));
    hbool_t is_restricted_flag = is_restricted ? 1 : 0;
    restricted_attr.write(H5::PredType::NATIVE_HBOOL, &is_restricted_flag);

    // Store complexity flag for coefficients
    // Check if coefficients exist before accessing
    if (has_coefficients()) {
      bool is_complex = detail::is_vector_variant_complex(get_coefficients());
      H5::Attribute complex_attr = group.createAttribute(
          "is_complex", H5::PredType::NATIVE_HBOOL, H5::DataSpace(H5S_SCALAR));
      hbool_t is_complex_flag = is_complex ? 1 : 0;
      complex_attr.write(H5::PredType::NATIVE_HBOOL, &is_complex_flag);

      // Store coefficients
      if (is_complex) {
        const auto& coeffs_complex =
            std::get<Eigen::VectorXcd>(get_coefficients());
        hsize_t coeff_dims = coeffs_complex.size();
        H5::DataSpace coeff_space(1, &coeff_dims);

        // Use HDF5's native complex number support - no data copying
        // Create compound type for complex numbers (real, imag)
        H5::CompType complex_type(sizeof(std::complex<double>));
        complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
        complex_type.insertMember("i", sizeof(double),
                                  H5::PredType::NATIVE_DOUBLE);

        H5::DataSet complex_dataset =
            group.createDataSet("coefficients", complex_type, coeff_space);
        // Write directly from Eigen's memory layout without copying
        complex_dataset.write(coeffs_complex.data(), complex_type);
      } else {
        const auto& coeffs_real = std::get<Eigen::VectorXd>(get_coefficients());
        hsize_t coeff_dims = coeffs_real.size();
        H5::DataSpace coeff_space(1, &coeff_dims);
        H5::DataSet coeff_dataset = group.createDataSet(
            "coefficients", H5::PredType::NATIVE_DOUBLE, coeff_space);
        // Write directly from Eigen's memory without copying
        coeff_dataset.write(coeffs_real.data(), H5::PredType::NATIVE_DOUBLE);
      }
    }

    if (has_configuration_set()) {
      // Store configuration set (delegates to ConfigurationSet serialization)
      H5::Group config_set_group = group.createGroup("configuration_set");
      get_configuration_set().to_hdf5(config_set_group);
    }

    _serialize_rdms_to_hdf5(group);

    // Serialize entropies if available
    if (_entropies.single_orbital) {
      hsize_t soe_dims = _entropies.single_orbital->size();
      H5::DataSpace soe_space(1, &soe_dims);
      H5::DataSet soe_dataset = group.createDataSet(
          "single_orbital_entropies", H5::PredType::NATIVE_DOUBLE, soe_space);
      soe_dataset.write(_entropies.single_orbital->data(),
                        H5::PredType::NATIVE_DOUBLE);
    }
    if (_entropies.mutual_information) {
      entropy_matrix_to_hdf5(group, "mutual_information",
                             *_entropies.mutual_information);
    }
    if (_entropies.two_orbital) {
      entropy_matrix_to_hdf5(group, "two_orbital_entropies",
                             *_entropies.two_orbital);
    }

  } catch (const H5::Exception& e) {
    throw std::runtime_error("HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

void Wavefunction::_to_hdf5_file(const std::string& filename) const {
  QDK_LOG_TRACE_ENTERING();
  try {
    H5::H5File file(filename, H5F_ACC_TRUNC);
    H5::Group wavefunction_group = file.createGroup("/wavefunction");
    to_hdf5(wavefunction_group);
  } catch (const H5::Exception& e) {
    throw std::runtime_error("HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

std::unique_ptr<WavefunctionContainer> WavefunctionContainer::from_hdf5(
    H5::Group& group) {
  QDK_LOG_TRACE_ENTERING();

  try {
    // Check version first
    H5::StrType string_type(H5::PredType::C_S1, H5T_VARIABLE);
    H5::Attribute version_attr = group.openAttribute("version");
    std::string version;
    version_attr.read(string_type, version);
    validate_serialization_version(SERIALIZATION_VERSION, version);

    // Load wavefunction type
    WavefunctionType type = WavefunctionType::SelfDual;
    if (group.attrExists("wavefunction_type")) {
      H5::Attribute wf_type_attr = group.openAttribute("wavefunction_type");
      std::string type_str;
      wf_type_attr.read(string_type, type_str);
      type = (type_str == "self_dual") ? WavefunctionType::SelfDual
                                       : WavefunctionType::NotSelfDual;
    }

    // Load container type
    if (!group.attrExists("container_type")) {
      throw std::runtime_error("HDF5 group missing 'container_type' attribute");
    }
    H5::Attribute type_attr = group.openAttribute("container_type");
    std::string container_type;
    type_attr.read(string_type, container_type);

    // Load coefficients if they exist
    VectorVariant coefficients;
    if (group.nameExists("coefficients")) {
      // Load complexity flag
      bool is_complex = false;
      if (group.attrExists("is_complex")) {
        H5::Attribute complex_attr = group.openAttribute("is_complex");
        hbool_t is_complex_flag;
        complex_attr.read(H5::PredType::NATIVE_HBOOL, &is_complex_flag);
        is_complex = (is_complex_flag != 0);
      }

      H5::DataSet coeff_dataset = group.openDataSet("coefficients");
      H5::DataSpace coeff_space = coeff_dataset.getSpace();
      hsize_t coeff_size = coeff_space.getSimpleExtentNpoints();

      if (is_complex) {
        // Check if it's complex compound type
        H5::DataType dtype = coeff_dataset.getDataType();
        if (dtype.getClass() != H5T_COMPOUND) {
          throw std::runtime_error(
              "Expected complex compound type in HDF5 coefficients dataset");
        }

        // Native complex compound type
        H5::CompType complex_type(sizeof(std::complex<double>));
        complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
        complex_type.insertMember("i", sizeof(double),
                                  H5::PredType::NATIVE_DOUBLE);

        Eigen::VectorXcd coeffs_complex(coeff_size);
        // Read directly into Eigen's memory without intermediate copying
        coeff_dataset.read(coeffs_complex.data(), complex_type);
        coefficients = coeffs_complex;
      } else {
        Eigen::VectorXd coeffs_real(coeff_size);
        // Read directly into Eigen's memory without copying
        coeff_dataset.read(coeffs_real.data(), H5::PredType::NATIVE_DOUBLE);
        coefficients = coeffs_real;
      }
    }

    // Load configuration set (delegates to ConfigurationSet deserialization)
    DeterminantVector determinants;
    std::shared_ptr<Orbitals> orbitals;
    std::string sector = Wavefunction::DEFAULT_SECTOR;
    if (group.nameExists("configuration_set")) {
      H5::Group config_set_group = group.openGroup("configuration_set");
      auto config_set = ConfigurationSet::from_hdf5(config_set_group);
      determinants = config_set.get_configurations();
      orbitals = config_set.get_orbitals();
      if (!config_set.sector_layout().empty()) {
        sector = config_set.sector_layout().front().first;
      }
    } else {
      determinants = {};
      orbitals = nullptr;
    }

    // Load entropies if available
    OrbitalEntropies entropies;
    if (group.nameExists("single_orbital_entropies")) {
      H5::DataSet soe_dataset = group.openDataSet("single_orbital_entropies");
      H5::DataSpace soe_space = soe_dataset.getSpace();
      hsize_t soe_size = soe_space.getSimpleExtentNpoints();
      Eigen::VectorXd soe_vec(soe_size);
      soe_dataset.read(soe_vec.data(), H5::PredType::NATIVE_DOUBLE);
      entropies.single_orbital = soe_vec;
    }
    entropies.mutual_information =
        entropy_matrix_from_hdf5(group, "mutual_information");
    entropies.two_orbital =
        entropy_matrix_from_hdf5(group, "two_orbital_entropies");

    if (container_type == "state_vector" || container_type == "cas" ||
        container_type == "sci" || container_type == "sd") {
      auto result = std::make_unique<StateVectorContainer>(
          coefficients, determinants, orbitals, std::nullopt, std::nullopt,
          sector, entropies, type);
      result->_deserialize_rdms_from_hdf5(group);
      return result;
    } else {
      throw std::runtime_error(
          "Did not expect to get here for containers other than "
          "state_vector/cas/sci/sd. Expected delegation to container-specific "
          "methods.");
    }
  } catch (const H5::Exception& e) {
    throw std::runtime_error("HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

std::shared_ptr<Wavefunction> Wavefunction::_from_json_file(
    const std::string& filename) {
  QDK_LOG_TRACE_ENTERING();
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error(
        "Unable to open Wavefunction JSON file '" + filename +
        "'. Please check that the file exists and you have read permissions.");
  }
  nlohmann::json j;
  file >> j;
  return from_json(j);
}

std::shared_ptr<Wavefunction> Wavefunction::_from_hdf5_file(
    const std::string& filename) {
  QDK_LOG_TRACE_ENTERING();
  // Disable HDF5 automatic error printing to stderr unless verbose mode
  if (hdf5_errors_should_be_suppressed()) {
    H5::Exception::dontPrint();
  }

  H5::H5File file;
  try {
    file.openFile(filename, H5F_ACC_RDONLY);
  } catch (const H5::Exception& e) {
    throw std::runtime_error("Unable to open Wavefunction HDF5 file '" +
                             filename + "'. " +
                             "Please check that the file exists, is a valid "
                             "HDF5 file, and you have read permissions.");
  }

  try {
    H5::Group wavefunction_group = file.openGroup("/wavefunction");
    return from_hdf5(wavefunction_group);
  } catch (const H5::Exception& e) {
    throw std::runtime_error(
        "Unable to read Wavefunction data from HDF5 file '" + filename + "'. " +
        "HDF5 error: " + std::string(e.getCDetailMsg()));
  }
}

std::string Wavefunction::get_summary() const {
  QDK_LOG_TRACE_ENTERING();
  std::ostringstream oss;
  oss << "Wavefunction Summary:\n";
  oss << "  Container type: " << _container->get_container_type() << "\n";
  if (has_container_type<MPSContainer>()) {
    const auto& mps = get_container<MPSContainer>();
    oss << "  Number of MPS sites: " << mps.num_sites() << "\n";
    oss << "  Complex: " << (mps.is_complex() ? "yes" : "no") << "\n";
    oss << "  Orthogonality center: "
        << (mps.orthogonality_center()
                ? std::to_string(*mps.orthogonality_center())
                : "unspecified")
        << "\n";
    oss << "  Total particles: "
        << (mps.has_active_num_particles()
                ? mps.total_num_particles()->get_summary()
                : "unavailable")
        << "\n";
    oss << "  Active particles: "
        << (mps.has_active_num_particles()
                ? mps.active_num_particles()->get_summary()
                : "unavailable")
        << "\n";
    return oss.str();
  }
  oss << "  Number of determinants: " << size() << "\n";
  oss << "  Wavefunction type: "
      << (get_type() == WavefunctionType::SelfDual ? "SelfDual" : "NotSelfDual")
      << "\n";
  oss << "  Complex: " << (is_complex() ? "yes" : "no") << "\n";

  // Particle counts: use v2 APIs and format conditionally on spin axis.
  auto total_count = total_num_particles();
  auto active_count = active_num_particles();
  auto symmetries = get_orbitals()->symmetries();
  bool has_spin = symmetries && symmetries->has_axis(AxisName::Spin);

  if (has_spin) {
    auto alpha_label = axes::alpha();
    auto beta_label = axes::beta();
    oss << "  Total electrons (α,β): (" << total_count->value(alpha_label)
        << "," << total_count->value(beta_label) << ")\n";
    oss << "  Active electrons (α,β): (" << active_count->value(alpha_label)
        << "," << active_count->value(beta_label) << ")\n";
  } else {
    oss << "  Total particles: " << total_count->value(SymmetryLabel{}) << "\n";
    oss << "  Active particles: " << active_count->value(SymmetryLabel{})
        << "\n";
  }

  // RDM availability
  oss << "  1-RDM available: " << (has_one_rdm_spin_dependent() ? "yes" : "no")
      << "\n";
  oss << "  2-RDM available: " << (has_two_rdm_spin_dependent() ? "yes" : "no")
      << "\n";

  if (auto orbitals = get_orbitals()) {
    oss << "  Orbitals: " << orbitals->get_num_molecular_orbitals() << " MOs";
    if (has_spin) {
      oss << ", "
          << (orbitals->is_restricted() ? "restricted" : "unrestricted");
    }
  } else {
    oss << "  Orbitals: none";
  }

  return oss.str();
}

void WavefunctionContainer::hash_update(
    qdk::chemistry::utils::HashContext& ctx) const {
  // Base class hashes the type
  hash_value(ctx, static_cast<int64_t>(_type));
  // Note: mutable RDM caches and entropies are excluded;
  // subclasses hash their own defining data
}

void Wavefunction::hash_update(qdk::chemistry::utils::HashContext& ctx) const {
  // Delegate to the container which has all the data
  _container->hash_update(ctx);
}

}  // namespace qdk::chemistry::data
