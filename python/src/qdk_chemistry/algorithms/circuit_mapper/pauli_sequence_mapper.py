"""QDK/Chemistry sequence structure evolution circuit mapper."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from itertools import chain
from typing import Any

from qdk import qsharp

from qdk_chemistry.data import Settings
from qdk_chemistry.data.circuit import Circuit, QsharpFactoryData
from qdk_chemistry.data.unitary_representation.base import UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    PauliProductFormulaContainer,
)
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .base import CircuitMapper

__all__: list[str] = ["PauliSequenceMapper", "PauliSequenceMapperSettings"]


def _pauli_evolution_parameters(container: PauliProductFormulaContainer) -> dict[str, Any]:
    """Prepare the Q# ``RepPauliExpParams`` payload shared by the Pauli-sequence mappers.

    Terms use a sparse encoding: each term contributes only the qubit indices it acts on and their
    Pauli axes, rather than one Pauli per system qubit, and an identity term keeps an empty row.
    The prefix, step and suffix terms are concatenated with their counts, so Q# repeats only the step.

    Args:
        container: The product formula to encode.

    Returns:
        Keyword arguments for the Q# ``RepPauliExpParams`` struct.

    """
    # Higher-order formulas reuse words; convert each ordered support only once per call.
    converted = {}
    indices, ops, angles = [], [], []
    for term in chain(container.prefix_terms, container.step_terms, container.suffix_terms):
        word = tuple(term.pauli_term.items())
        if word not in converted:
            converted[word] = (
                [index for index, axis in word if axis != "I"],
                [getattr(qsharp.Pauli, axis) for _, axis in word if axis != "I"],
            )
        sites, axes = converted[word]
        indices.append(sites)
        ops.append(axes)
        angles.append(term.angle)
    return {
        "pauliIndices": indices,
        "pauliOps": ops,
        "pauliCoefficients": angles,
        "repetitions": container.step_reps,
        "numPrefixTerms": len(container.prefix_terms),
        "numSuffixTerms": len(container.suffix_terms),
    }


class PauliSequenceMapperSettings(Settings):
    """Settings for PauliSequenceMapper."""

    def __init__(self):
        """Initialize PauliSequenceMapperSettings with default values."""
        super().__init__()
        self._set_default(
            "compute_capacity",
            "int",
            -1,
            "Maximum number of compute qubits for standalone evolution. Set to -1 to disable Q# memory placement.",
        )


class PauliSequenceMapper(CircuitMapper):
    r"""Circuit mapper using Pauli product formula term sequences.

    Given a unitary expressed as a Pauli product formula
    :math:`U \approx \left[ \prod_j e^{-i\theta_j P_j} \right]^{r}`, this mapper constructs
    a circuit for :math:`U` using the following pattern:

    1. Each Pauli operator :math:`P_j` is basis-rotated into the :math:`Z` basis.
    2. Qubits involved in :math:`P_j` are entangled into a sequence using CNOT gates.
    3. A :math:`R_z` rotation implements
        :math:`e^{-i\,\theta_j\,P_j} \;\rightarrow\; R_z(2 \theta_j)`.
    4. The basis rotations and entangling operations are uncomputed.

    Notes:
        * Requires a ``PauliProductFormulaContainer`` for the unitary representation.

    """

    def __init__(self):
        """Initialize the PauliSequenceMapper."""
        super().__init__()
        self._settings = PauliSequenceMapperSettings()

    def name(self) -> str:
        """Return the algorithm name."""
        return "pauli_sequence"

    def type_name(self) -> str:
        """Return circuit_mapper as the algorithm type name."""
        return "circuit_mapper"

    def _run_impl(self, evolution: UnitaryRepresentation) -> Circuit:
        r"""Construct a quantum circuit implementing the given unitary.

        Args:
            evolution: The unitary representation to map into a circuit.

        Returns:
            Circuit: A quantum circuit implementing the unitary.

        Raises:
            ValueError: If the container type is unsupported or compute_capacity is neither -1 nor positive.

        """
        unitary_container = evolution.get_container()
        if not isinstance(unitary_container, PauliProductFormulaContainer):
            raise ValueError(
                f"The {evolution.get_container_type()} container type is not supported. "
                "PauliSequenceMapper only supports PauliProductFormula containers."
            )

        compute_capacity = self._settings.get("compute_capacity")
        if compute_capacity != -1 and compute_capacity <= 0:
            raise ValueError(f"compute_capacity must be -1 or a positive integer. Got {compute_capacity}.")

        evo_params = _pauli_evolution_parameters(unitary_container)
        evolution_op = QSHARP_UTILS.PauliExp.MakeRepPauliExpOp(evo_params)
        target_indices = list(range(unitary_container.num_qubits))

        factory = QsharpFactoryData(
            program=QSHARP_UTILS.PauliExp.MakeRepPauliExpCircuitWithComputeCapacity,
            parameter={"evo_params": evo_params, "target_indices": target_indices, "computeCapacity": compute_capacity},
        )

        return Circuit(
            qsharp_op=evolution_op,
            qsharp_factory=factory,
            num_qubits=unitary_container.num_qubits,
        )
