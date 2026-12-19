"""QDK/Chemistry circuit mappers that synthesize unitary matrices and isometries."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import warnings
from abc import abstractmethod
from copy import deepcopy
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
            "Whether to leave the right factor V out, so the circuit realizes M @ V.T on its first columns. "
            "Use circuit_from_synthesis() with the same synthesize() result that supplies V.",
        )


class _UnitarySynthesisMapper(CircuitMapper):
    r"""Base mapper that synthesizes a real isometry :math:`M` from a UnitaryMatrixContainer.

    All rotations use quantized Givens angles :cite:`Clements2016` applied by phase-gradient addition.
    """

    _qsharp_prefix: str
    _max_added_qubits: int | None = None

    def __init__(self):
        """Initialize the mapper with the shared settings."""
        super().__init__()
        self._settings = UnitarySynthesisMapperSettings()

    def type_name(self) -> str:
        """Return ``circuit_mapper``."""
        return "circuit_mapper"

    @abstractmethod
    def _synthesize(self, container: UnitaryMatrixContainer, num_input_qubits: int) -> dict[str, Any]:
        """Return the fields of the Q# ``{_qsharp_prefix}Synthesis`` struct."""

    def synthesize(self, unitary: UnitaryRepresentation) -> dict[str, Any]:
        """Decompose the matrix without building a Q# operation.

        When omitting the dense right factor, pass this result to ``circuit_from_synthesis``
        and use its ``rightFactor``. A separate ``run`` can choose a different basis.

        Args:
            unitary: The unitary representation holding a UnitaryMatrixContainer.

        Returns:
            dict[str, Any]: The struct fields, register widths and ``maxSwapBits``, and ``rightFactor`` V if dense.

        Raises:
            ValueError: If the container or the settings are invalid for the matrix.

        """
        container = unitary.get_container()
        if not isinstance(container, UnitaryMatrixContainer):
            raise ValueError(
                f"The {unitary.get_container_type()} container type is not supported; "
                f"{self.name()} requires a unitary_matrix container."
            )
        num_qubits = container.num_qubits
        smallest = (container.num_columns - 1).bit_length()
        if self._max_added_qubits is not None:
            smallest = max(smallest, num_qubits - self._max_added_qubits)
        num_input_qubits = self._settings.get("num_input_qubits")
        if num_input_qubits == -1:
            num_input_qubits = smallest
        elif not smallest <= num_input_qubits <= num_qubits:
            raise ValueError(
                f"num_input_qubits={num_input_qubits} is invalid for {self.name()} on a {num_qubits}-qubit matrix "
                f"with {container.num_columns} columns. It must be at least {smallest} and at most {num_qubits}."
            )
        return {
            **self._synthesize(container, num_input_qubits),
            "maxSwapBits": self._settings.get("max_swap_address_bits"),
            "numInputQubits": num_input_qubits,
            "numAddedQubits": num_qubits - num_input_qubits,
            "rotationBitPrecision": self._settings.get("rotation_bit_precision"),
        }

    def _run_impl(self, unitary: UnitaryRepresentation) -> Circuit:
        """Synthesize the circuit of the isometry in ``unitary``.

        Args:
            unitary: The unitary representation holding a UnitaryMatrixContainer.

        Returns:
            Circuit: The circuit, whose qubits include the phase gradient when ``allocate_phase_gradient`` is False.

        Raises:
            ValueError: If the container or the settings are invalid for the matrix.

        """
        synthesis = self.synthesize(unitary)
        synthesis.pop("rightFactor", None)
        return self._build_circuit(synthesis)

    def circuit_from_synthesis(self, synthesis: dict[str, Any]) -> Circuit:
        """Build a circuit from one decomposition without recomputing it or consuming its right factor.

        Args:
            synthesis: The result of ``synthesize`` from this mapper.

        Returns:
            Circuit: The circuit using the stored angles, widths and precision and this mapper's phase-gradient policy.

        """
        # The QIR factory retains its parameters. Snapshot caller-owned lists, but not the unused V.
        return self._build_circuit({key: deepcopy(value) for key, value in synthesis.items() if key != "rightFactor"})

    def _build_circuit(self, synthesis: dict[str, Any]) -> Circuit:
        """Build the operation and its standalone QIR factory from owned Q# struct fields."""
        num_target = synthesis["numInputQubits"] + synthesis["numAddedQubits"]
        if num_target >= 4:
            warnings.warn(
                f"Compiling this {num_target}-qubit synthesis to QIR can require substantial time and memory "
                "because sign corrections depend on measurements. Hashing, saving and QDK full-state execution "
                "can trigger compilation. Use Circuit.estimate() for resource estimates without QIR.",
                UserWarning,
                stacklevel=3,
            )
        module, prefix = QSHARP_UTILS.IsometrySynthesis, self._qsharp_prefix
        qsharp_synthesis = getattr(module, f"{prefix}Synthesis")(**synthesis)
        if self._settings.get("allocate_phase_gradient"):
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
            num_qubits=num_target + num_gradient_ancillas,
            metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_ancillas),
        )


class DenseUnitarySynthesisMapper(_UnitarySynthesisMapper):
    """Isometry synthesis by cosine-sine decompositions :cite:`Berry2025,Rupprecht2026` that adds at most two qubits."""

    _qsharp_prefix = "DenseIsometry"
    _max_added_qubits = 2

    def __init__(self):
        """Initialize the DenseUnitarySynthesisMapper."""
        super().__init__()
        self._settings = DenseUnitarySynthesisMapperSettings()

    def name(self) -> str:
        """Return ``unitary_synthesis_dense``."""
        return "unitary_synthesis_dense"

    def _synthesize(self, container: UnitaryMatrixContainer, num_input_qubits: int) -> dict[str, Any]:
        """Return the fields of the Q# ``DenseIsometrySynthesis`` struct and the right factor ``V``."""
        rotation_angles, layers, signs, right_factor = dense_isometry_synthesis(
            container.to_dense(), 1 << num_input_qubits, omit_right_factor=self._settings.get("omit_right_factor")
        )
        givens = [_givens_to_qsharp(angles, layer_signs) for angles, layer_signs in zip(layers, signs, strict=True)]
        num_mixing = 2 if len(rotation_angles) == 3 else 0
        return {
            "rotationAngles": rotation_angles.tolist(),
            "mixingGivens": givens[1 : 1 + num_mixing],
            "blockGivens": givens[0],
            "rightFactorGivens": givens[1 + num_mixing :],
            "rightFactor": right_factor,
        }


class BlockSparseUnitarySynthesisMapper(_UnitarySynthesisMapper):
    """Isometry synthesis as QROAM permutations around a block-diagonal orthogonal matrix :cite:`Rupprecht2026`."""

    _qsharp_prefix = "BlockSparseIsometry"

    def name(self) -> str:
        """Return ``unitary_synthesis_block_sparse``."""
        return "unitary_synthesis_block_sparse"

    def _synthesize(self, container: UnitaryMatrixContainer, num_input_qubits: int) -> dict[str, Any]:  # noqa: ARG002
        """Return the fields of the Q# ``BlockSparseIsometrySynthesis`` struct."""
        # The permutations act on the whole register, so the input width only splits the Q# arguments.
        row_permutation, column_permutation, angles, signs = block_sparse_isometry_synthesis(container.matrix)
        return {
            "columnPermutation": column_permutation,
            "rowPermutation": row_permutation,
            "blockGivens": _givens_to_qsharp(angles, signs),
        }


def _givens_to_qsharp(angles: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    """Return the fields of the Q# ``GivensDecomposition`` struct from angles indexed by layer and pair."""
    shifts = [int(np.flatnonzero(layer)[0] % 2) for layer in angles]
    return {
        "layerAngles": [layer[shift::2].tolist() for layer, shift in zip(angles, shifts, strict=True)],
        "layerShifted": [shift == 1 for shift in shifts],
        "phases": (signs < 0).tolist(),
    }
