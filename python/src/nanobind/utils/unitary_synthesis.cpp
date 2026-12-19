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
and on 0, 1, or 2 ancillary qubits that start in ``|0>``. Column ``a`` of ``M``
is the output for input ``|a>``. In row ``q * N + b``, the ancillary qubits encode
``q`` and the input register encodes ``b``. With no ancillary qubits and a square ``M``,
this synthesizes a general orthogonal matrix.

Read products right to left (Rupprecht and Wölk, arXiv:2605.28489, Fig. 5).
With no ancillary qubits the circuit is ``B``. With one it is ``B R_0 V``, where
``V`` acts on the input register and ``R_0`` rotates the ancillary qubit ``q0``.
With two it is ``B R_2 W_1 CNOT R_1 W_0 CNOT R_0 V``. Here ``q0`` is the low bit
of ``q`` and ``q1`` the high bit. Both CNOTs target ``q0`` controlled by ``q1``.
``R_1`` targets ``q1`` controlled by ``q0``; ``R_2`` targets ``q0`` controlled by ``q1``.
``W_0`` and ``W_1`` act on the input register controlled by ``q0`` and ``q1``, respectively.

Each ``R_j`` applies ``Ry(t) = exp(-i t Y / 2)`` with ``t`` selected by the input
register. ``B`` acts on all rows, with one N-by-N block per ancillary state.
Each orthogonal factor is ``D L[m-1] ... L[0]``. Entry ``(j, k)`` gives the full
Givens angle ``t`` for the pair ``(k, k + 1)`` in ``L[j]``:
``[[cos(t), -sin(t)], [sin(t), cos(t)]]``. Zero means no rotation.
``D`` is the diagonal of the sign vector.

Args:
    isometry (numpy.ndarray): Matrix with ``N``, ``2N``, or ``4N`` rows and between 1 and ``N`` orthonormal columns.
    num_input_states (int): Number ``N >= 1`` of basis states of the input register.
    omit_right_factor (bool): Whether to leave ``V`` out, so that the circuit realizes ``isometry @ V.T``.

Returns:
    tuple: One zero-padded row of ``N`` angles per ``R_j``; Givens angles and signs for ``B``, ``W_0``, ``W_1`` and the identity-padded ``V`` as present; and the unpadded ``V`` (identity if no ancillary qubits).

Raises:
    ValueError: If the shape is unsupported or the matrix is not a finite isometry.
    RuntimeError: If the singular value or cosine-sine decomposition fails to converge.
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
