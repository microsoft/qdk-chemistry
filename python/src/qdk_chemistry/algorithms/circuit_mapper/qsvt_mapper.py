"""Map a QSVT representation to a coherent quantum filter and a one-attempt Q# entry point."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from qdk_chemistry.data import AlgorithmRef, Circuit, Settings, UnitaryRepresentation
from qdk_chemistry.data.circuit import CircuitMetadata, QsharpFactoryData
from qdk_chemistry.data.unitary_representation.containers.qsvt import QSVTContainer
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .base import CircuitMapper
from .psp_mapper import PSPMapper

__all__ = ["QSVTMapper", "QSVTMapperSettings"]


class QSVTMapperSettings(Settings):
    """Settings for mapping the bare oracle queried by QSVT."""

    def __init__(self) -> None:
        """Delegate the choice of PREPARE and SELECT to the existing block-encoding mapper."""
        super().__init__()
        self._set_default(
            "block_encoding_mapper",
            "algorithm_ref",
            AlgorithmRef("circuit_mapper", "prepare_select_prepare"),
            "Mapper of the inner unit-power Pauli LCU; configure PREPARE and SELECT on this reference.",
        )
        self._set_default(
            "cache_oracle_estimates",
            "bool",
            False,
            "Cache oracle gate counts for fast standalone estimates; use the default for depth and peak qubits.",
        )


class QSVTMapper(CircuitMapper):
    """Apply native QSVT phases on [system | block ancillas | extraction flag | phase gradient].

    The reusable operation neither measures nor retries. The standalone circuit prepares the
    shared gradient once, applies one attempt to the zero input, and reads the non-gradient
    qubits in register order. Use ``Circuit.metadata.success_zero_qubits`` to identify success.
    """

    def __init__(self) -> None:
        """Initialize block-encoding mapper settings."""
        super().__init__()
        self._settings = QSVTMapperSettings()

    def type_name(self) -> str:
        """Return the existing circuit mapper family."""
        return "circuit_mapper"

    def name(self) -> str:
        """Return the QSVT variant name."""
        return "qsvt"

    def _run_impl(self, unitary: UnitaryRepresentation) -> Circuit:
        """Map the bare encoding once and interleave its operation and adjoint with flag rotations."""
        if not isinstance(unitary, UnitaryRepresentation):
            raise TypeError("QSVT mapper requires a UnitaryRepresentation.")
        container = unitary.get_container()
        if not isinstance(container, QSVTContainer):
            raise ValueError(f"QSVT mapper requires a QSVT representation, got {container.type!r}.")
        mapper = self._create_nested("block_encoding_mapper")
        if not isinstance(mapper, PSPMapper) or mapper.type_name() != "circuit_mapper":
            raise ValueError("QSVT requires a prepare_select_prepare block_encoding_mapper.")
        encoding = UnitaryRepresentation(container.block_encoding)
        block = mapper.run(encoding)
        oracle = block._qsharp_op  # noqa: SLF001
        if oracle is None or block.num_qubits is None:
            raise ValueError("The block encoding must declare its register width and a composable Q# operation.")
        gradient = block.metadata.num_phase_gradient_ancillas
        system = container.num_system_qubits
        flag = block.num_qubits - gradient
        if flag < system + container.block_encoding.num_prepare_ancillas:
            raise ValueError("The mapped block encoding is too narrow for its system and SELECT registers.")

        phases = list(container.phases)
        num_block_ancillas = flag - system
        qsharp_op = QSHARP_UTILS.QSVT.MakeQSVTOp(oracle, phases, system, num_block_ancillas)
        if self._settings.get("cache_oracle_estimates"):
            cache_name = f"QSVTBlockEncoding_{mapper.hash(encoding)}"
            oracle = QSHARP_UTILS.CircuitComposition.MakeEstimateCachedOp(cache_name, oracle)
        return Circuit(
            qsharp_op=qsharp_op,
            qsharp_factory=QsharpFactoryData(
                program=QSHARP_UTILS.QSVT.MakeQSVTCircuit,
                parameter={
                    "blockEncoding": oracle,
                    "phases": phases,
                    "numSystemQubits": system,
                    "numBlockAncillas": num_block_ancillas,
                    "numGradientQubits": gradient,
                },
            ),
            num_qubits=block.num_qubits + 1,
            metadata=CircuitMetadata(
                num_phase_gradient_ancillas=gradient, success_zero_qubits=tuple(range(system, flag + 1))
            ),
        )
