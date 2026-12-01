// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <limits>
#include <memory>
#include <qdk/chemistry/algorithms/effective_hamiltonian.hpp>
#include <qdk/chemistry/data/settings.hpp>
#include <string>

namespace qdk::chemistry::algorithms::microsoft {

/**
 * @class DsrgPT2Settings
 * @brief Settings for the DSRG-MRPT2 downfold.
 */
class DsrgPT2Settings : public data::Settings {
 public:
  DsrgPT2Settings() {
    set_default(
        "flow_parameter", 0.5,
        "Gaussian-source DSRG flow s, in inverse squared energy units; zero "
        "leaves the bare operator over P.",
        data::BoundConstraint<double>{0.0, std::numeric_limits<double>::max()});
    set_default("include_three_body_cumulant", true,
                "Include three-body cumulant contributions; set false to "
                "neglect the 3-RDM and three-body cumulant.");
  }
  ~DsrgPT2Settings() override = default;
};

/**
 * @brief DSRG-MRPT2 downfold of the window's core and virtual orbitals onto
 * the target space P.
 *
 * Emits the second-order DSRG effective Hamiltonian for a CI reference,
 * truncated to two-body terms in reference normal order and returned in bare
 * normal order over `p_indices`. Every correlated or singly occupied orbital
 * of the reference must lie in `p_indices`; reference core and virtual
 * orbitals inside `p_indices` are embedded into the reference, and reference
 * active orbitals that are doubly occupied or empty in every nonzero
 * determinant outside `p_indices` are folded as core or virtual. The
 * `flow_parameter` setting is the flow s in Eh^-2; zero leaves the
 * bare operator over `p_indices`.
 * Restricted input gives a restricted result, built from reference densities
 * averaged over spin rotations; unrestricted input gives an unrestricted
 * result. Restricted and same-spin two-body blocks are 4-fold (not 8-fold)
 * symmetric, and the unrestricted mixed-spin block is 2-fold Hermitian.
 */
class DsrgPT2Constructor : public EffectiveHamiltonianConstructor {
 public:
  DsrgPT2Constructor() { _settings = std::make_unique<DsrgPT2Settings>(); }
  ~DsrgPT2Constructor() override = default;

  std::string name() const final { return "qdk_dsrg_pt2"; }

 protected:
  std::shared_ptr<data::Hamiltonian> _run_impl(
      std::shared_ptr<data::Wavefunction> reference,
      std::shared_ptr<data::Hamiltonian> hamiltonian,
      std::shared_ptr<const data::SymmetryBlockedIndexSet> p_indices)
      const override;
};

}  // namespace qdk::chemistry::algorithms::microsoft
