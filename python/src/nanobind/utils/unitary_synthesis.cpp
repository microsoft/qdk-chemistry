// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <nanobind/nanobind.h>

#include <qdk/chemistry/utils/unitary_synthesis.hpp>

#include "eigen.hpp"
#include "stl.hpp"

namespace nb = nanobind;

void bind_unitary_synthesis(nb::module_& module) {
  auto unitary_synthesis =
      module.def_submodule("unitary_synthesis", "Unitary synthesis utilities.");
  unitary_synthesis.def("dense_isometry_synthesis",
                        &qdk::chemistry::utils::dense_isometry_synthesis,
                        R"(
Decompose a dense real isometry into Ry rotations and signed Givens layers.

Row ``q * N + b`` encodes ancillary state ``q`` and input state ``b``.
For 0, 1 or 2 ancillas starting in ``|0>``, the circuit is respectively ``B``,
``B R_0 V`` or ``B R_2 W_1 CNOT R_1 W_0 CNOT R_0 V`` (rightmost first).
``R_0`` rotates the low ancilla ``q0``. ``R_1`` targets ``q1`` controlled by ``q0``.
``R_2`` and both CNOTs target ``q0`` controlled by ``q1``.
``V`` acts on the input register, as do ``W_0`` and ``W_1`` controlled by ``q0``
and ``q1``, respectively (arXiv:2605.28489, Fig. 5).
``Ry(t)`` uses the half-angle ``t/2``; Givens rotations use the full angle ``t``.
Each factor is ``D L[m-1] ... L[0]``, where ``D`` is the diagonal of the sign
vector and angle ``(j, k)`` rotates the pair ``(k, k + 1)`` in layer ``L[j]``.

Args:
    isometry: Matrix with ``N``, ``2N`` or ``4N`` rows and 1 to ``N`` orthonormal columns.
    num_input_states: Number ``N`` of input basis states.
    omit_right_factor: Omit ``V`` to implement ``isometry @ V.T``.

Returns:
    tuple: Ry angles (one zero-padded row of length ``N`` per ``R_j``), Givens layers and signs for ``B`` (all rows), the W factors and padded ``V`` as present, and the unpadded ``V``.

Raises:
    ValueError: Unsupported shape or input that is not a finite isometry.
    RuntimeError: A decomposition failed to converge.
)",
                        nb::arg("isometry"), nb::arg("num_input_states"),
                        nb::arg("omit_right_factor") = false,
                        nb::call_guard<nb::gil_scoped_release>());
  unitary_synthesis.def("block_sparse_isometry_synthesis",
                        &qdk::chemistry::utils::block_sparse_isometry_synthesis,
                        R"(
Decompose a sparse real isometry into ``P_r B P_c`` with block-diagonal ``B``.

Args:
    isometry (scipy.sparse.sparray | numpy.ndarray): Matrix with orthonormal columns and at least as many rows as columns.

Returns:
    tuple: Target row held by each row of ``B``, column of ``B`` holding each target column, and the Givens angles and signs of ``B``.

Raises:
    ValueError: If the matrix is empty, wider than tall, or not a finite isometry.
    RuntimeError: If a block's singular value decomposition fails to converge.
)",
                        nb::arg("isometry"),
                        nb::call_guard<nb::gil_scoped_release>());
}
