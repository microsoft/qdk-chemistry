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
Synthesize a dense real isometry with cosine-sine decompositions.

The circuit acts on an input register with ``N = num_input_states`` basis states
and on 0, 1, or 2 ancillary qubits that start in ``|0>``. Row ``q * N + b`` of
the isometry ``M`` is the basis state with the input register in ``|b>``, and
column ``a`` is the output for the input ``|a>``. With no ancillary qubit and a
square ``M``, this synthesizes a general orthogonal matrix.

Following Rupprecht and Wölk (arXiv:2605.28489), the circuit is ``B`` for no
ancillary qubit, ``B R_0 V`` for one, and ``B R_2 W_1 CNOT R_1 W_0 CNOT R_0 V``
for two. ``V`` acts on the input register, each ``R_j`` rotates one ancillary
qubit by Ry with an angle chosen by the input state, ``W_0`` and ``W_1`` act on
the input register controlled by one ancillary qubit, and ``B`` is block
diagonal over the ancillary-qubit states. Each orthogonal factor is
``D L[m-1] ... L[0]``: entry ``(j, k)`` of its angle matrix is the angle with
which ``L[j]`` applies ``[[cos, -sin], [sin, cos]]`` to the pair ``(k, k + 1)``,
zero if idle, and ``D`` is the diagonal of its sign vector.

Args:
    isometry (numpy.ndarray): Matrix with ``N``, ``2N``, or ``4N`` rows and between 1 and ``N`` orthonormal columns.
    num_input_states (int): Number ``N >= 1`` of basis states of the input register.
    omit_right_factor (bool): Whether to leave ``V`` out, so that the circuit realizes ``isometry @ V.T``.

Returns:
    tuple: Ry angles of ``R_0``, ``R_1``, and ``R_2`` by row; Givens angles and signs of ``B``, ``W_0``, ``W_1``, and ``V`` padded to ``N``, as present; and ``V``.

Raises:
    ValueError: If the shape is unsupported or the matrix is not a finite isometry.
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
)",
                        nb::arg("isometry"),
                        nb::call_guard<nb::gil_scoped_release>());
}
