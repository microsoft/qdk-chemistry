// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>

#include <qdk/chemistry/algorithms/effective_hamiltonian.hpp>

#include "factory_bindings.hpp"
#include "qdk/chemistry/algorithms/microsoft/effective_hamiltonian/dsrg_pt2.hpp"
#include "qdk/chemistry/algorithms/microsoft/effective_hamiltonian/ducc.hpp"
#include "stl.hpp"

namespace nb = nanobind;
using namespace qdk::chemistry::algorithms;
using namespace qdk::chemistry::data;

class EffectiveHamiltonianConstructorBase
    : public EffectiveHamiltonianConstructor {
 public:
  NB_TRAMPOLINE(EffectiveHamiltonianConstructor);
  std::string name() const override { NB_OVERRIDE_PURE(name); }

  std::vector<std::string> aliases() const override { NB_OVERRIDE(aliases); }

  void replace_settings(std::shared_ptr<Settings> new_settings) {
    this->_settings = std::move(new_settings);
  }

  void validate_inputs(
      const std::shared_ptr<Wavefunction>& reference,
      const std::shared_ptr<Hamiltonian>& hamiltonian,
      const std::shared_ptr<const SymmetryBlockedIndexSet>& p_indices) const {
    this->_validate_inputs(reference, hamiltonian, p_indices);
  }

 protected:
  std::shared_ptr<Hamiltonian> _run_impl(
      std::shared_ptr<Wavefunction> reference,
      std::shared_ptr<Hamiltonian> hamiltonian,
      std::shared_ptr<const SymmetryBlockedIndexSet> p_indices) const override {
    NB_OVERRIDE_PURE(_run_impl, reference, hamiltonian, p_indices);
  }
};

void bind_effective_hamiltonian_constructor(nb::module_& m) {
  nb::class_<EffectiveHamiltonianConstructor,
             EffectiveHamiltonianConstructorBase>
      constructor(m, "EffectiveHamiltonianConstructor", R"(
Abstract base class for effective-Hamiltonian construction.

Concrete implementations construct an effective Hamiltonian from a reference
wavefunction and an input Hamiltonian in the explicitly specified P-space.

``p_indices`` holds absolute molecular-orbital indices, drawn from the same
index universe as ``Orbitals.active_indices()``.

The returned Hamiltonian is expressed over ``P`` and must satisfy:

- its orbitals have ``active_indices()`` equal to ``p_indices``;
- its orbitals classify fully occupied orbitals of :math:`Q = W \setminus P`
  as inactive and unoccupied orbitals of ``Q`` as virtual, while preserving
  the input Hamiltonian's inactive orbitals;
- its inactive Fock matrix, when present, is consistent with the output
  inactive orbitals and may therefore differ from the input Hamiltonian's
  inactive Fock matrix;
- the scalar shift from folding in ``Q`` is added to the constant (zero-body)
  energy term, and the remaining ``Q`` contribution is folded into the
  integrals.

The returned Hamiltonian already includes the contribution of ``Q``, and its
orbitals do not encode it: correlate only ``P`` with it, and use it directly,
since a Hamiltonian constructor run on its orbitals computes the bare
Hamiltonian.

Input validation is opt-in. ``run()`` does not validate its arguments; concrete
implementations decide whether to call ``_validate_inputs``.

Examples:
    >>> import qdk_chemistry.algorithms as alg
    >>> constructor = alg.create("effective_hamiltonian_constructor", "algorithm_name")
    >>> effective_hamiltonian = constructor.run(reference, hamiltonian, p_indices)
)");

  constructor.def(nb::init<>(), R"(
Create an ``EffectiveHamiltonianConstructor`` instance.

Default constructor for the abstract base class; typically called via
``super().__init__()`` from a derived class.
)");
  constructor.def("run", &EffectiveHamiltonianConstructor::run,
                  nb::arg("reference").none(), nb::arg("hamiltonian").none(),
                  nb::arg("p_indices").none(), R"(
Construct the effective Hamiltonian acting on the target space ``P``.

Args:
    reference: Reference wavefunction providing the reference state.
    hamiltonian: Input Hamiltonian built over the whole window :math:`W = P \cup Q`.
    p_indices: Absolute molecular-orbital indices of the target space ``P``, which must lie within the input Hamiltonian's active orbital window.

Returns:
    The effective Hamiltonian acting on ``P``, following the output contract documented on this class.
)");
  constructor.def("settings", &EffectiveHamiltonianConstructor::settings,
                  nb::rv_policy::reference_internal, R"(
Access the constructor's configuration settings.

Returns:
    qdk_chemistry.data.Settings: Reference to the settings object.
)");
  constructor.def(
      "_validate_inputs",
      [](const EffectiveHamiltonianConstructor& instance,
         const std::shared_ptr<Wavefunction>& reference,
         const std::shared_ptr<Hamiltonian>& hamiltonian,
         const std::shared_ptr<const SymmetryBlockedIndexSet>& p_indices) {
        dynamic_cast<const EffectiveHamiltonianConstructorBase&>(instance)
            .validate_inputs(reference, hamiltonian, p_indices);
      },
      nb::arg("reference").none(), nb::arg("hamiltonian").none(),
      nb::arg("p_indices").none(), R"(
Validate the common input-space contract.

Validation is opt-in: ``run()`` never calls this helper. Concrete
implementations may call it from ``_run_impl`` before performing
method-specific validation or computation.

Args:
    reference: Reference wavefunction whose active orbital space must be a subset of the input Hamiltonian's active orbital window.
    hamiltonian: Input Hamiltonian defining the outer orbital window.
    p_indices: Target P-space as absolute molecular-orbital indices, which must be a subset of the input Hamiltonian's active orbital window.

Raises:
    ValueError: If an input is null, the orbital bases or spin restrictions are incompatible, or the spaces do not satisfy :math:`P \subseteq W_H` and :math:`W_{\mathrm{ref}} \subseteq W_H`.
)");
  constructor.def_prop_rw(
      "_settings",
      [](EffectiveHamiltonianConstructor& instance) -> Settings& {
        return instance.settings();
      },
      [](EffectiveHamiltonianConstructor& instance,
         std::shared_ptr<Settings> new_settings) {
        dynamic_cast<EffectiveHamiltonianConstructorBase&>(instance)
            .replace_settings(std::move(new_settings));
      },
      nb::rv_policy::reference_internal, R"(
Internal settings object property.

Allows derived classes to replace the settings object with a specialized
Settings subclass in their constructor.
)");
  constructor.def("name", &EffectiveHamiltonianConstructor::name, R"(
The algorithm's name.

Returns:
    str: The name of the algorithm
)");
  constructor.def("aliases", &EffectiveHamiltonianConstructor::aliases, R"(
The algorithm's aliases.

Returns:
    list[str]: All registered names for the algorithm
)");
  constructor.def("type_name", &EffectiveHamiltonianConstructor::type_name, R"(
The algorithm's type name.

Returns:
    str: The type name of the algorithm
)");
  constructor.def("hash", &EffectiveHamiltonianConstructor::hash,
                  nb::arg("reference"), nb::arg("hamiltonian"),
                  nb::arg("p_indices"), R"(
Compute a deterministic content hash for a run with these inputs.

Args:
    reference: Reference wavefunction providing the reference state.
    hamiltonian: Input Hamiltonian built over the whole window :math:`W = P \cup Q`.
    p_indices: Target ``P`` indices within the input Hamiltonian's active orbital window.

Returns:
    str: 16-character hex content hash.
)");
  constructor.def("__repr__", [](const EffectiveHamiltonianConstructor&) {
    return "<qdk_chemistry.algorithms.EffectiveHamiltonianConstructor>";
  });

  qdk::chemistry::python::bind_create_nested(constructor);
  qdk::chemistry::python::bind_algorithm_factory<
      EffectiveHamiltonianConstructorFactory, EffectiveHamiltonianConstructor,
      EffectiveHamiltonianConstructorBase>(
      m, "EffectiveHamiltonianConstructorFactory");

  nb::class_<microsoft::DuccConstructor, EffectiveHamiltonianConstructor>(
      m, "QdkDuccConstructor", R"(
Double unitary coupled-cluster (DUCC) downfolding with real T1 and T2 amplitudes.

The reference wavefunction carries amplitudes over the same orbital window as
the input Hamiltonian and a single-determinant reference. Restricted closed-shell
and unrestricted open-shell references, including frozen-core windows, are supported.
The output preserves the input spin restriction.

The ``level`` setting is an integer from 0 to 2, with default 2.
Level 0 performs bare downfolding without commutator corrections.
)")
      .def(nb::init<>());

  nb::class_<microsoft::DsrgPT2Constructor, EffectiveHamiltonianConstructor>(
      m, "QdkDsrgPT2Constructor", R"(
DSRG-MRPT2 downfold of the window's core and virtual orbitals onto the target
space ``P`` (``p_indices``).

Emits the second-order driven similarity renormalization group (DSRG)
Hamiltonian for a CI reference, truncated to two-body terms in reference
normal order and returned in bare normal order over ``p_indices``. The
reference must be a real determinant expansion whose correlated and singly
occupied orbitals lie in ``p_indices``; reference core and virtual orbitals
inside ``p_indices`` are embedded, and reference active orbitals that are
doubly occupied or empty in every nonzero determinant outside ``p_indices``
are folded as core or virtual. The ``flow_parameter`` setting is the
Gaussian-source flow ``s`` in inverse squared energy units, :math:`E_h^{-2}`
for molecules (default ``0.5``; ``0`` returns the bare operator over
``p_indices``). Setting ``include_three_body_cumulant`` to ``False`` (default
``True``) neglects the 3-RDM and three-body cumulant. Restricted input gives a
restricted result, built from reference densities averaged over spin rotations; unrestricted input gives an
unrestricted result. The restricted and same-spin two-body blocks are 4-fold
(not 8-fold) symmetric, and the unrestricted mixed-spin block is 2-fold
Hermitian. The factory name is ``"qdk_dsrg_pt2"``.

Typical usage:

.. code-block:: python

    import qdk_chemistry.algorithms as alg

    downfolder = alg.create("effective_hamiltonian_constructor", "qdk_dsrg_pt2")
    h_eff = downfolder.run(cas_wavefunction, window_hamiltonian, p_indices)

See Also:
    :class:`EffectiveHamiltonianConstructor`
    :class:`qdk_chemistry.data.Wavefunction`
    :class:`qdk_chemistry.data.Hamiltonian`
)")
      .def(nb::init<>(), R"(
Default constructor.

Initializes a DSRG-MRPT2 downfold with default settings.
)");
}
