// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "qdk/chemistry/algorithms/microsoft/jk_builder.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>

#include <qdk/chemistry/algorithms/jk_builder.hpp>
#include <string>
#include <vector>

#include "factory_bindings.hpp"
#include "stl.hpp"

namespace nb = nanobind;
using namespace qdk::chemistry::algorithms;
using namespace qdk::chemistry::data;

using JKReturnType = std::pair<std::shared_ptr<const SymmetryBlockedTensor<2>>,
                               std::shared_ptr<const SymmetryBlockedTensor<2>>>;
using JKGradientReturnType = std::pair<std::shared_ptr<NuclearGradients>,
                                       std::shared_ptr<NuclearGradients>>;

class JKBuilderBase : public JKBuilder {
 public:
  NB_TRAMPOLINE(JKBuilder);

  std::string name() const override { NB_OVERRIDE_PURE(name); }

  std::vector<std::string> aliases() const override { NB_OVERRIDE(aliases); }

  void replace_settings(std::shared_ptr<Settings> new_settings) {
    this->_settings = std::move(new_settings);
  }

 protected:
  JKReturnType _run_impl(std::shared_ptr<BasisSet> basis_set,
                         std::shared_ptr<const TwoBodyKernel> j_kernel,
                         std::shared_ptr<const TwoBodyKernel> k_kernel,
                         std::shared_ptr<const SymmetryBlockedTensor<2>>
                             densities) const override {
    NB_OVERRIDE_PURE(_run_impl, basis_set, j_kernel, k_kernel, densities);
  }
};

class JKGradientBuilderBase : public JKGradientBuilder {
 public:
  NB_TRAMPOLINE(JKGradientBuilder);

  std::string name() const override { NB_OVERRIDE_PURE(name); }

  std::vector<std::string> aliases() const override { NB_OVERRIDE(aliases); }

  void replace_settings(std::shared_ptr<Settings> new_settings) {
    this->_settings = std::move(new_settings);
  }

 protected:
  JKGradientReturnType _run_impl(std::shared_ptr<BasisSet> basis_set,
                                 std::shared_ptr<const TwoBodyKernel> j_kernel,
                                 std::shared_ptr<const TwoBodyKernel> k_kernel,
                                 std::shared_ptr<const SymmetryBlockedTensor<2>>
                                     densities) const override {
    NB_OVERRIDE_PURE(_run_impl, basis_set, j_kernel, k_kernel, densities);
  }
};

void bind_jk_builder(nb::module_& m) {
  nb::class_<JKBuilder, JKBuilderBase> builder(m, "JKBuilder",
                                               R"(
Abstract base class for J/K builders.

A J/K builder builds the mean-field Coulomb matrices
:math:`J[P_s]_{mn} = \sum_{ls} (mn|g_J|ls) P_{s,ls}` and exchange matrices
:math:`K[P_s]_{mn} = \sum_{ls} (ml|g_K|ns) P_{s,ls}` of the density matrix
:math:`P_s` of each spin block, with the two-body kernels :math:`g_J` and
:math:`g_K`. A ``None`` kernel skips its matrix. The ``qdk`` SCF solver builds
its J and K matrices with the builder named by its ``jk_builder`` setting.

Examples:
    >>> import qdk_chemistry.algorithms as alg
    >>> from qdk_chemistry.data import CoulombKernel
    >>> from qdk_chemistry.data.symmetry import make_spin_diagonal_rank2_sbt
    >>> coulomb = CoulombKernel()
    >>> J, K = alg.create("jk_builder").run(basis_set, coulomb, coulomb, make_spin_diagonal_rank2_sbt(density))
)");

  builder.def(nb::init<>(), R"(
Create a ``JKBuilder`` instance.

Default constructor for the abstract base class; typically called via
``super().__init__()`` from a derived class.
)");
  builder.def("run", &JKBuilder::run, nb::arg("basis_set"),
              nb::arg("j_kernel").none(), nb::arg("k_kernel").none(),
              nb::arg("densities"),
              R"(
Build the Coulomb and exchange matrices of density matrices.

Args:
    basis_set (qdk_chemistry.data.BasisSet): Basis set whose atomic orbitals, in their order and with each contracted shell normalized, index the matrices.
    j_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of J, or ``None`` to skip J.
    k_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of K, or ``None`` to skip K.
    densities (qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2): Symmetric density matrices, the alpha-alpha and beta-beta blocks of a spin-diagonal tensor.

Returns:
    tuple[qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2 | None, qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2 | None]: J and K of each density matrix, in the spin structure of ``densities``, each ``None`` if skipped.
)");
  builder.def("settings", &JKBuilder::settings,
              nb::rv_policy::reference_internal, R"(
Access the builder's configuration settings.

Returns:
    qdk_chemistry.data.Settings: Reference to the settings object.
)");
  builder.def_prop_rw(
      "_settings",
      [](JKBuilder& instance) -> Settings& { return instance.settings(); },
      [](JKBuilder& instance, std::shared_ptr<Settings> new_settings) {
        dynamic_cast<JKBuilderBase&>(instance).replace_settings(
            std::move(new_settings));
      },
      nb::rv_policy::reference_internal, R"(
Internal settings object property.

Allows derived classes to replace the settings object with a specialized
Settings subclass in their constructor.
)");
  builder.def("name", &JKBuilder::name, R"(
The algorithm's name.

Returns:
    str: The name of the algorithm
)");
  builder.def("aliases", &JKBuilder::aliases, R"(
The algorithm's aliases.

Returns:
    list[str]: All registered names for the algorithm
)");
  builder.def("type_name", &JKBuilder::type_name, R"(
The algorithm's type name.

Returns:
    str: The type name of the algorithm
)");
  builder.def("hash", &JKBuilder::hash, nb::arg("basis_set"),
              nb::arg("j_kernel").none(), nb::arg("k_kernel").none(),
              nb::arg("densities"),
              R"(
Compute a deterministic content hash for a run with these inputs.

Args:
    basis_set (qdk_chemistry.data.BasisSet): Basis set.
    j_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of J.
    k_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of K.
    densities (qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2): Density matrices.

Returns:
    str: 16-character hex content hash.
)");
  builder.def("__repr__", [](const JKBuilder&) {
    return "<qdk_chemistry.algorithms.JKBuilder>";
  });

  qdk::chemistry::python::bind_create_nested(builder);

  nb::class_<microsoft::JKBuilder, JKBuilder>(m, "QdkJKBuilder", R"(
QDK implementation of the J/K builder.

Evaluates the integrals of :class:`~qdk_chemistry.data.CoulombKernel`,
:class:`~qdk_chemistry.data.ErfCoulombKernel`, and
:class:`~qdk_chemistry.data.ErfcCoulombKernel` with Libint2, directly or in
memory as selected by the ``eri_method`` setting, and keeps the integral data
of each kernel of the last basis set for later runs.
)")
      .def(nb::init<>(), R"(
Default constructor.
)");

  qdk::chemistry::python::bind_algorithm_factory<JKBuilderFactory, JKBuilder,
                                                 JKBuilderBase>(
      m, "JKBuilderFactory");

  nb::class_<JKGradientBuilder, JKGradientBuilderBase> gradient_builder(
      m, "JKGradientBuilder", R"(
Abstract base class for J/K gradient builders.

A J/K gradient builder builds the nuclear gradients, at fixed density matrices
:math:`P_s`, of the mean-field Coulomb energy
:math:`E_J = \tfrac{1}{2} \operatorname{Tr}(P J[P])` with
:math:`P = P_\alpha + P_\beta` and of the exchange energy
:math:`E_K = -\tfrac{1}{2} \sum_s \operatorname{Tr}(P_s K[P_s])`, with
:math:`J` and :math:`K` of the kernels :math:`g_J` and :math:`g_K` as in
:class:`JKBuilder`. The ``qdk`` SCF solver builds its analytic gradients with
the builder named by its ``jk_gradient_builder`` setting.
)");

  gradient_builder.def(nb::init<>(), R"(
Create a ``JKGradientBuilder`` instance.

Default constructor for the abstract base class; typically called via
``super().__init__()`` from a derived class.
)");
  gradient_builder.def("run", &JKGradientBuilder::run, nb::arg("basis_set"),
                       nb::arg("j_kernel").none(), nb::arg("k_kernel").none(),
                       nb::arg("densities"), R"(
Build the nuclear gradients of the Coulomb and exchange energies.

Args:
    basis_set (qdk_chemistry.data.BasisSet): Basis set, as in :meth:`JKBuilder.run`.
    j_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of J, or ``None`` to skip :math:`E_J`.
    k_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of K, or ``None`` to skip :math:`E_K`.
    densities (qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2): Density matrices, as in :meth:`JKBuilder.run`.

Returns:
    tuple[qdk_chemistry.data.NuclearGradients | None, qdk_chemistry.data.NuclearGradients | None]: The gradients of :math:`E_J` and :math:`E_K` on the basis set's structure, each ``None`` if skipped.
)");
  gradient_builder.def("settings", &JKGradientBuilder::settings,
                       nb::rv_policy::reference_internal, R"(
Access the builder's configuration settings.

Returns:
    qdk_chemistry.data.Settings: Reference to the settings object.
)");
  gradient_builder.def_prop_rw(
      "_settings",
      [](JKGradientBuilder& instance) -> Settings& {
        return instance.settings();
      },
      [](JKGradientBuilder& instance, std::shared_ptr<Settings> new_settings) {
        dynamic_cast<JKGradientBuilderBase&>(instance).replace_settings(
            std::move(new_settings));
      },
      nb::rv_policy::reference_internal, R"(
Internal settings object property.

Allows derived classes to replace the settings object with a specialized
Settings subclass in their constructor.
)");
  gradient_builder.def("name", &JKGradientBuilder::name, R"(
The algorithm's name.

Returns:
    str: The name of the algorithm
)");
  gradient_builder.def("aliases", &JKGradientBuilder::aliases, R"(
The algorithm's aliases.

Returns:
    list[str]: All registered names for the algorithm
)");
  gradient_builder.def("type_name", &JKGradientBuilder::type_name, R"(
The algorithm's type name.

Returns:
    str: The type name of the algorithm
)");
  gradient_builder.def("hash", &JKGradientBuilder::hash, nb::arg("basis_set"),
                       nb::arg("j_kernel").none(), nb::arg("k_kernel").none(),
                       nb::arg("densities"), R"(
Compute a deterministic content hash for a run with these inputs.

Args:
    basis_set (qdk_chemistry.data.BasisSet): Basis set.
    j_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of J.
    k_kernel (qdk_chemistry.data.TwoBodyKernel | None): Kernel of K.
    densities (qdk_chemistry.data.symmetry.SymmetryBlockedTensorRank2): Density matrices.

Returns:
    str: 16-character hex content hash.
)");
  gradient_builder.def("__repr__", [](const JKGradientBuilder&) {
    return "<qdk_chemistry.algorithms.JKGradientBuilder>";
  });

  qdk::chemistry::python::bind_create_nested(gradient_builder);

  nb::class_<microsoft::JKGradientBuilder, JKGradientBuilder>(
      m, "QdkJKGradientBuilder", R"(
QDK implementation of the J/K gradient builder.

Evaluates the integral derivatives of the kernels of :class:`QdkJKBuilder`
directly with Libint2 and keeps the integral screening data of each kernel of
the last basis set for later runs.
)")
      .def(nb::init<>(), R"(
Default constructor.
)");

  qdk::chemistry::python::bind_algorithm_factory<
      JKGradientBuilderFactory, JKGradientBuilder, JKGradientBuilderBase>(
      m, "JKGradientBuilderFactory");
}
