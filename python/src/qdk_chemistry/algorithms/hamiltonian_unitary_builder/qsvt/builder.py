"""Hamiltonian unitary builder for a QSVT filter specified by native projector phases."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from qdk_chemistry.algorithms.hamiltonian_unitary_builder.base import (
    HamiltonianUnitaryBuilder,
    HamiltonianUnitaryBuilderSettings,
)
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.block_encoding.lcu import LCUBuilder
from qdk_chemistry.data import AlgorithmRef, HamiltonianDescription, QubitOperator, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.qsvt import QSVTContainer

__all__ = ["QSVTBuilder", "QSVTBuilderSettings"]


class QSVTBuilderSettings(HamiltonianUnitaryBuilderSettings):
    """Native phase sequence and the builder of the encoded operator."""

    def __init__(self) -> None:
        """Use a plain unit-power Pauli LCU unless explicitly configured otherwise."""
        super().__init__()
        self._set_default("phases", "vector<double>", [], "QSVT projector angles in radians, first applied first.")
        self._set_default(
            "block_encoding_builder",
            "algorithm_ref",
            AlgorithmRef("hamiltonian_unitary_builder", "lcu"),
            "Builder of the plain unit-power Pauli LCU block encoding.",
        )


class QSVTBuilder(HamiltonianUnitaryBuilder):
    """Describe a coherent, real-polynomial QSVT transform of a Hermitian Pauli Hamiltonian."""

    def __init__(self) -> None:
        """Initialize the QSVT settings."""
        super().__init__()
        self._settings = QSVTBuilderSettings()

    def name(self) -> str:
        """Return the registry variant name."""
        return "qsvt"

    def type_name(self) -> str:
        """Return the existing Hamiltonian unitary builder family."""
        return "hamiltonian_unitary_builder"

    def _run_impl(self, qubit_hamiltonian: HamiltonianDescription) -> UnitaryRepresentation:
        """Wrap one normalized Pauli LCU with the configured phase sequence."""
        if not isinstance(qubit_hamiltonian, QubitOperator):
            raise TypeError("QSVT requires a Pauli QubitOperator.")
        if self._settings.get("power") != 1:
            raise ValueError("QSVT requires power=1.")
        builder = self._create_nested("block_encoding_builder")
        if not isinstance(builder, LCUBuilder):
            raise ValueError("QSVT requires an LCU block_encoding_builder.")
        if builder.settings().get("quantum_walk") or builder.settings().get("power") != 1:
            raise ValueError("QSVT requires a plain LCU with quantum_walk=False and power=1.")
        block, scale = builder._build_lcu_with_scale(qubit_hamiltonian)  # noqa: SLF001
        return UnitaryRepresentation(QSVTContainer(block, scale, self._settings.get("phases")))
