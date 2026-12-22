"""QDK/Chemistry circuit mappers that synthesize unitary matrices and isometries."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from qdk_chemistry._core.utils.unitary_synthesis import block_sparse_isometry_synthesis, dense_isometry_synthesis
from qdk_chemistry.data import Settings
from qdk_chemistry.data.circuit import Circuit, CircuitMetadata, QsharpFactoryData
from qdk_chemistry.data.unitary_representation.containers.unitary_matrix import UnitaryMatrixContainer
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .base import CircuitMapper

if TYPE_CHECKING:
    from qdk_chemistry.data.unitary_representation.base import UnitaryRepresentation

__all__: list[str] = [
    "BlockSparseUnitarySynthesisMapper",
    "DenseUnitarySynthesisMapper",
    "DenseUnitarySynthesisMapperSettings",
    "UnitarySynthesisMapperSettings",
]


class UnitarySynthesisMapperSettings(Settings):
    """Settings shared by the unitary synthesis mappers."""

    def __init__(self):
        """Initialize the shared unitary synthesis settings."""
        super().__init__()
        self._set_default(
            "rotation_bit_precision",
            "int",
            10,
            "Bits per rotation angle (1 to 30, default 10). Rounding errors can accumulate across layers. "
            "For large matrices or sequences of circuits, increase the precision and check the final fidelity. "
            "With one bit, Ry can only apply I or -I, so rotations cannot transfer amplitude between basis states.",
            (1, 30),
        )
        self._set_default(
            "allocate_phase_gradient",
            "bool",
            True,
            "Whether the operation allocates its own phase gradient; when False it acts on "
            "[target | phase gradient] and the caller prepares the trailing rotation_bit_precision qubits.",
        )
        self._set_default(
            "num_input_qubits",
            "int",
            -1,
            "Width of the input register, the low target qubits, with the others starting in |0>; "
            "-1 selects the smallest allowed width.",
            (-1, 62),
        )
        self._set_default(
            "max_swap_address_bits",
            "int",
            -1,
            "Upper bound on the address width k of each QROAM swap network of the table lookups; "
            "-1 leaves each loader's cost model to choose, 0 forces plain select, "
            "and a positive value limits each loader to widths at or below it.",
            (-1, 30),
        )


class DenseUnitarySynthesisMapperSettings(UnitarySynthesisMapperSettings):
    """Settings for the DenseUnitarySynthesisMapper."""

    def __init__(self):
        """Initialize the settings for DenseUnitarySynthesisMapper."""
        super().__init__()
        self._set_default(
            "omit_right_factor",
            "bool",
            False,
            "Return the input-side factor V separately so the circuit realizes M @ V.T on its first columns.",
        )


class DenseUnitarySynthesisMapper(CircuitMapper):
    """Forward-only isometry synthesis by cosine-sine decompositions :cite:`Berry2025,Rupprecht2026`.

    The circuit adds at most two qubits.
    ``run()`` returns ``(circuit, V)`` with the unpadded input-side factor, or ``(circuit, None)`` if none was omitted.
    """

    def __init__(self):
        """Initialize the dense synthesis settings."""
        super().__init__()
        self._settings = DenseUnitarySynthesisMapperSettings()

    def type_name(self) -> str:
        """Return ``circuit_mapper``."""
        return "circuit_mapper"

    def name(self) -> str:
        """Return ``unitary_synthesis_dense``."""
        return "unitary_synthesis_dense"

    def _run_impl(self, unitary: UnitaryRepresentation) -> tuple[Circuit, np.ndarray | None]:
        """Build the circuit and any omitted factor from the same decomposition."""
        container, num_input_qubits = _synthesis_inputs(self, unitary, max_added_qubits=2)
        omit = self._settings.get("omit_right_factor")
        rotation_angles, layers, signs, right_factor = dense_isometry_synthesis(
            container.to_dense(), 1 << num_input_qubits, omit_right_factor=omit
        )
        givens = [_givens_to_qsharp(angles, layer_signs) for angles, layer_signs in zip(layers, signs, strict=True)]
        num_mixing = 2 if len(rotation_angles) == 3 else 0
        fields = {
            "rotationAngles": rotation_angles.tolist(),
            "mixingGivens": givens[1 : 1 + num_mixing],
            "blockGivens": givens[0],
            "rightFactorGivens": givens[1 + num_mixing :],
        }
        circuit = _synthesis_circuit("DenseIsometry", self._settings, container.num_qubits, num_input_qubits, fields)
        return circuit, right_factor if omit and len(rotation_angles) else None


class BlockSparseUnitarySynthesisMapper(CircuitMapper):
    """Forward-only synthesis by QROAM permutations around a block-diagonal orthogonal matrix :cite:`Rupprecht2026`.

    ``run()`` returns ``(circuit, None)`` because this decomposition has no input-side factor to omit.
    """

    def __init__(self):
        """Initialize the block-sparse synthesis settings."""
        super().__init__()
        self._settings = UnitarySynthesisMapperSettings()

    def type_name(self) -> str:
        """Return ``circuit_mapper``."""
        return "circuit_mapper"

    def name(self) -> str:
        """Return ``unitary_synthesis_block_sparse``."""
        return "unitary_synthesis_block_sparse"

    def _run_impl(self, unitary: UnitaryRepresentation) -> tuple[Circuit, None]:
        """Permute the full register into and out of the block basis."""
        container, num_input_qubits = _synthesis_inputs(self, unitary)
        row_permutation, column_permutation, angles, signs = block_sparse_isometry_synthesis(container.matrix)
        fields = {
            "columnPermutation": column_permutation,
            "rowPermutation": row_permutation,
            "blockGivens": _givens_to_qsharp(angles, signs),
        }
        circuit = _synthesis_circuit(
            "BlockSparseIsometry", self._settings, container.num_qubits, num_input_qubits, fields
        )
        return circuit, None


def _synthesis_inputs(
    mapper: CircuitMapper, unitary: UnitaryRepresentation, *, max_added_qubits: int | None = None
) -> tuple[UnitaryMatrixContainer, int]:
    """Validate the matrix and choose an input width that can hold every specified column."""
    container = unitary.get_container()
    if not isinstance(container, UnitaryMatrixContainer):
        raise ValueError(
            f"The {unitary.get_container_type()} container type is not supported; "
            f"{mapper.name()} requires a unitary_matrix container."
        )
    num_qubits = container.num_qubits
    smallest = (container.num_columns - 1).bit_length()
    if max_added_qubits is not None:
        smallest = max(smallest, num_qubits - max_added_qubits)
    num_input_qubits = mapper.settings().get("num_input_qubits")
    if num_input_qubits == -1:
        num_input_qubits = smallest
    elif not smallest <= num_input_qubits <= num_qubits:
        raise ValueError(
            f"num_input_qubits={num_input_qubits} is invalid for {mapper.name()} on a {num_qubits}-qubit matrix "
            f"with {container.num_columns} columns. It must be at least {smallest} and at most {num_qubits}."
        )
    return container, num_input_qubits


def _synthesis_circuit(
    prefix: str,
    settings: Settings,
    num_qubits: int,
    num_input_qubits: int,
    fields: dict[str, Any],
) -> Circuit:
    """Build the live Q# operation and its standalone QIR factory."""
    synthesis = {
        **fields,
        "maxSwapBits": settings.get("max_swap_address_bits"),
        "numInputQubits": num_input_qubits,
        "numAddedQubits": num_qubits - num_input_qubits,
        "rotationBitPrecision": settings.get("rotation_bit_precision"),
    }
    if num_qubits >= 4:
        warnings.warn(
            f"Compiling this {num_qubits}-qubit synthesis to QIR can require substantial time and memory "
            "because sign corrections depend on measurements. Hashing, saving and QDK full-state execution "
            "can trigger compilation. Use Circuit.estimate() for resource estimates without QIR.",
            UserWarning,
            stacklevel=4,
        )
    module = QSHARP_UTILS.IsometrySynthesis
    qsharp_synthesis = getattr(module, f"{prefix}Synthesis")(**synthesis)
    if settings.get("allocate_phase_gradient"):
        qsharp_op = getattr(module, f"Make{prefix}Op")(qsharp_synthesis)
        num_gradient_ancillas = 0
    else:
        qsharp_op = getattr(module, f"Make{prefix}OpWithPhaseGradient")(qsharp_synthesis)
        num_gradient_ancillas = synthesis["rotationBitPrecision"]
    # An exported circuit has no caller to own the gradient, so it always allocates its own.
    program = getattr(module, f"Make{prefix}Circuit")
    return Circuit(
        qsharp_op=qsharp_op,
        qsharp_factory=QsharpFactoryData(program=program, parameter={"synthesis": synthesis}),
        num_qubits=num_qubits + num_gradient_ancillas,
        metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_ancillas),
    )


def _givens_to_qsharp(angles: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    """Pack Clements rotations :cite:`Clements2016` by layer and adjacent pair for Q#."""
    shifts = [int(np.flatnonzero(layer)[0] % 2) for layer in angles]
    return {
        "layerAngles": [layer[shift::2].tolist() for layer, shift in zip(angles, shifts, strict=True)],
        "layerShifted": [shift == 1 for shift in shifts],
        "phases": (signs < 0).tolist(),
    }
