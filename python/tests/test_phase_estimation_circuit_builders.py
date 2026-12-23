"""Tests for phase estimation circuit builders (core)."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import json
from dataclasses import dataclass
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
from qdk.test_utils import dump_operation_on_state

from qdk_chemistry.algorithms import create
from qdk_chemistry.algorithms.circuit_executor.qdk import QdkSparseStateSimulator
from qdk_chemistry.algorithms.circuit_mapper.psp_mapper import PSPMapper
from qdk_chemistry.algorithms.controlled_circuit_mapper import ControlledPauliSequenceMapper, ControlledPSPMapper
from qdk_chemistry.algorithms.phase_estimation.circuit_builder.iterative_builder import (
    QdkIterativeQpeCircuitBuilder,
    _validate_iteration_inputs,
)
from qdk_chemistry.algorithms.phase_estimation.circuit_builder.standard_builder import (
    QdkStandardQpeCircuitBuilder,
)
from qdk_chemistry.algorithms.state_preparation import identity_state_prep
from qdk_chemistry.data import (
    AlgorithmRef,
    Circuit,
    FermiHubbardModelHamiltonianDescription,
    LatticeGeometry,
    QubitOperator,
    UnitaryRepresentation,
)
from qdk_chemistry.data.circuit import CircuitMetadata, QsharpFactoryData
from qdk_chemistry.data.unitary_representation.containers.base import UnitaryContainer
from qdk_chemistry.utils import Logger
from qdk_chemistry.utils.qsharp import QSHARP_UTILS, get_qsharp_context


@pytest.mark.parametrize("prepare", ["dense_pure_state", "alias_sampling"])
@pytest.mark.parametrize("builder_type", [QdkStandardQpeCircuitBuilder, QdkIterativeQpeCircuitBuilder])
def test_lcu_qpe_supplies_prepare_work_qubits(prepare: str, builder_type: type) -> None:
    """LCU QPE executes the declared PREPARE register, including alias garbage."""
    hamiltonian = QubitOperator(["X", "Z"], np.array([0.5, 0.5]))
    energy, vectors = np.linalg.eigh(np.array([[0.5, 0.5], [0.5, -0.5]]))
    state_params = {
        "rowMap": [0],
        "stateVector": vectors[:, 0].tolist(),
        "expansionOps": [],
        "numQubits": 1,
    }
    state_prep = Circuit(
        qsharp_factory=QsharpFactoryData(
            program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit, parameter=state_params
        ),
        qsharp_op=QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_params),
        num_qubits=1,
    )
    prepare_ref = (
        AlgorithmRef("state_prep", prepare, bits_precision=2)
        if prepare == "alias_sampling"
        else AlgorithmRef("state_prep", prepare)
    )
    builder = builder_type(
        num_bits=3,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "lcu", quantum_walk=True),
        controlled_circuit_mapper=AlgorithmRef(
            "controlled_circuit_mapper", "prepare_select_prepare", prepare=prepare_ref
        ),
    )
    if isinstance(builder, QdkIterativeQpeCircuitBuilder):
        builder.settings().set("num_iteration", 0)
    circuit = builder.run(state_prep, hamiltonian)[0]
    result = QdkSparseStateSimulator().run(circuit, shots=8)
    num_prepare = 7 if prepare == "alias_sampling" else 1
    num_phase = 1 if isinstance(builder, QdkIterativeQpeCircuitBuilder) else 3
    assert circuit.num_qubits == num_phase + 1 + num_prepare

    if isinstance(builder, QdkStandardQpeCircuitBuilder):
        state = np.asarray(
            dump_operation_on_state(circuit._qsharp_op, circuit.num_qubits, context=get_qsharp_context())
        )
        probabilities = np.sum(np.abs(state.reshape(8, -1)) ** 2, axis=1)
        # The phase register is little-endian, while dumped state indices are big-endian.
        probabilities = probabilities[[int(f"{index:03b}"[::-1], 2) for index in range(8)]]
        np.testing.assert_allclose(probabilities, [0, 0, 0, 0.5, 0, 0.5, 0, 0], atol=1e-10)
        np.testing.assert_allclose(np.cos(2 * np.pi * np.array([3, 5]) / 8), energy[0], atol=1e-10)
        assert set(result.bitstring_counts) <= {"011", "101"}
    else:
        assert result.bitstring_counts == {"1": 8}


@pytest.mark.parametrize("prepare", ["dense_pure_state", "alias_sampling"])
def test_combined_lcu_iqpe_supplies_prepare_work_qubits(prepare: str) -> None:
    """Combined IQPE preserves the mapper's work register through every adaptive round."""
    prepare_ref = (
        AlgorithmRef("state_prep", prepare, bits_precision=2)
        if prepare == "alias_sampling"
        else AlgorithmRef("state_prep", prepare)
    )
    builder = QdkIterativeQpeCircuitBuilder(
        num_bits=3,
        combine_iterations=True,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "lcu", quantum_walk=True),
        controlled_circuit_mapper=AlgorithmRef(
            "controlled_circuit_mapper", "prepare_select_prepare", prepare=prepare_ref
        ),
    )
    circuit = builder.run(identity_state_prep(1), QubitOperator(["I", "Z"], np.array([0.5, 0.5])))[0]
    assert circuit.num_qubits == 2 + (7 if prepare == "alias_sampling" else 1)
    assert QdkSparseStateSimulator().run(circuit, shots=8).bitstring_counts == {"000": 8}


@pytest.mark.parametrize("mapper", ["pauli_sequence", "cswap_pauli_sequence"])
@pytest.mark.parametrize("builder_type", [QdkStandardQpeCircuitBuilder, QdkIterativeQpeCircuitBuilder])
def test_trotter_qpe_preserves_phase_and_callable_width(mapper: str, builder_type: type) -> None:
    """A single Z term has phase 1/8; CSWAP scratch remains internal."""
    hamiltonian = QubitOperator(["Z"], np.array([-0.5]))
    builder = builder_type(
        num_bits=3,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=float(np.pi / 2)),
        controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", mapper),
    )
    if isinstance(builder, QdkIterativeQpeCircuitBuilder):
        builder.settings().set("num_iteration", 0)
    circuit = builder.run(identity_state_prep(1), hamiltonian)[0]
    assert circuit.num_qubits == (2 if isinstance(builder, QdkIterativeQpeCircuitBuilder) else 4)
    if isinstance(builder, QdkStandardQpeCircuitBuilder):
        state = np.asarray(
            dump_operation_on_state(circuit._qsharp_op, circuit.num_qubits, context=get_qsharp_context())
        )
        probabilities = np.sum(np.abs(state.reshape(8, -1)) ** 2, axis=1)
        probabilities = probabilities[[int(f"{index:03b}"[::-1], 2) for index in range(8)]]
        np.testing.assert_allclose(probabilities, [0, 1, 0, 0, 0, 0, 0, 0], atol=1e-10)
    else:
        assert QdkSparseStateSimulator().run(circuit, shots=8).bitstring_counts == {"1": 8}


@pytest.mark.parametrize("mode", ["standard", "iterative", "combined"])
def test_qpe_preserves_legacy_mapper_width_with_warning(mode: str) -> None:
    """Mappers without width metadata retain the previous allocation and still execute."""
    map_unitary = ControlledPSPMapper._run_impl

    def legacy_mapper(mapper: ControlledPSPMapper, unitary: UnitaryRepresentation) -> Circuit:
        mapped = map_unitary(mapper, unitary)
        return Circuit(qsharp_factory=mapped._qsharp_factory, qsharp_op=mapped._qsharp_op)

    builder_type = QdkStandardQpeCircuitBuilder if mode == "standard" else QdkIterativeQpeCircuitBuilder
    builder = builder_type(
        num_bits=2,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "lcu", quantum_walk=True),
        controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", "prepare_select_prepare"),
    )
    if mode != "standard":
        builder.settings().update({"num_iteration": 0, "combine_iterations": mode == "combined"})
    with (
        patch.object(ControlledPSPMapper, "_run_impl", legacy_mapper),
        pytest.warns(DeprecationWarning, match="num_qubits.*deprecated"),
    ):
        circuit = builder.run(identity_state_prep(1), QubitOperator(["I", "Z"], np.array([0.5, 0.5])))[0]

    assert circuit.num_qubits == (4 if mode == "standard" else 3)
    result = QdkSparseStateSimulator().run(circuit, shots=1)
    assert result.bitstring_counts == {("0" if mode == "iterative" else "00"): 1}


@pytest.mark.parametrize(
    ("width", "gradient", "shares_gradient", "message"),
    [
        (1, 0, True, "including its control"),
        (2, 1, True, "including its control and phase gradient"),
        (3, 1, False, "shared phase gradient"),
    ],
)
def test_qpe_rejects_incompatible_mapper_requirements(
    width: int, gradient: int, shares_gradient: bool, message: str
) -> None:
    """Explicitly incompatible callable requirements do not use the legacy fallback."""
    mapped = Circuit(
        qasm="OPENQASM 3.0;",
        num_qubits=width,
        metadata=CircuitMetadata(num_phase_gradient_ancillas=gradient),
    )
    with (
        patch.object(ControlledPauliSequenceMapper, "run", return_value=mapped),
        patch.object(QdkStandardQpeCircuitBuilder, "_shares_phase_gradient", shares_gradient),
        pytest.raises(ValueError, match=message),
    ):
        QdkStandardQpeCircuitBuilder(num_bits=1).run(identity_state_prep(1), QubitOperator(["Z"], np.array([1.0])))


def test_standard_qpe_rejects_incompatible_power_widths() -> None:
    """Controlled powers must agree on the target register shared by standard QPE."""
    builder = QdkStandardQpeCircuitBuilder(num_bits=2)
    with (
        patch.object(
            builder,
            "_create_controlled_circuit",
            side_effect=[
                (Circuit(qasm="OPENQASM 3.0;", num_qubits=3), 1),
                (Circuit(qasm="OPENQASM 3.0;", num_qubits=4), 2),
            ],
        ),
        pytest.raises(ValueError, match="same system and ancilla widths"),
    ):
        builder.run(identity_state_prep(1), QubitOperator(["Z"], np.array([1.0])))


def test_unary_qpe_rejects_missing_block_encoding_operation() -> None:
    """An absent block operation fails before it can enter the unary schedule."""
    builder = create("qpe_circuit_builder", "qdk_unary", num_queries=3)
    with (
        patch.object(PSPMapper, "run", return_value=Circuit(qasm="OPENQASM 3.0;", num_qubits=2)),
        pytest.raises(RuntimeError, match="Block encoding has no Q# operation"),
    ):
        builder.run(identity_state_prep(1), QubitOperator(["X", "Z"], np.array([0.5, 0.5])))


@dataclass(frozen=True)
class CircuitBuilderProblem:
    """Container describing a reproducible circuit builder test scenario."""

    label: str
    hamiltonian: QubitOperator
    state_prep: Circuit
    evolution_time: float
    num_bits: int
    num_qubits: int


@pytest.fixture
def two_qubit_circuit_problem() -> CircuitBuilderProblem:
    """Return the two-qubit circuit builder test scenario."""
    hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ"], coefficients=[0.25, 0.5])
    state_vector = [0.6, 0.0, 0.0, 0.8]
    state_prep_params = {"rowMap": [1, 0], "stateVector": state_vector, "expansionOps": [], "numQubits": 2}
    factories = QsharpFactoryData(
        program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit, parameter=state_prep_params
    )
    qsharp_op = QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params)

    return CircuitBuilderProblem(
        label="two_qubit_reference",
        hamiltonian=hamiltonian,
        state_prep=Circuit(qsharp_factory=factories, qsharp_op=qsharp_op),
        evolution_time=float(np.pi / 2.0),
        num_bits=4,
        num_qubits=3,  # 2 system + 1 ancilla
    )


@pytest.fixture
def four_qubit_circuit_problem() -> CircuitBuilderProblem:
    """Return the four-qubit circuit builder test scenario."""
    hamiltonian = QubitOperator(pauli_strings=["XXXX", "ZZZZ"], coefficients=[0.25, 4.5])
    state_vector = np.zeros(2**4, dtype=float)
    state_vector[int("1000", 2)] = 0.8
    state_vector[int("0111", 2)] = -0.6
    state_prep_params = {
        "rowMap": [3, 2, 1, 0],
        "stateVector": state_vector.tolist(),
        "expansionOps": [],
        "numQubits": 4,
    }
    factories = QsharpFactoryData(
        program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit, parameter=state_prep_params
    )
    qsharp_op = QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params)

    return CircuitBuilderProblem(
        label="four_qubit_reference",
        hamiltonian=hamiltonian,
        state_prep=Circuit(qsharp_factory=factories, qsharp_op=qsharp_op),
        evolution_time=float(np.pi / 8.0),
        num_bits=6,
        num_qubits=5,  # 4 system + 1 ancilla
    )


class TestIterativeQpeCircuitBuilder:
    """Tests for the iterative phase estimation circuit builder."""

    def test_mid_shots_setting(self) -> None:
        """Internal repetitions have their own builder setting, independent of executor shots."""
        assert QdkIterativeQpeCircuitBuilder().settings().get("mid_shots") == 3
        builder = QdkIterativeQpeCircuitBuilder(mid_shots=5)
        assert builder.settings().get("mid_shots") == 5
        builder_keys = builder.settings().keys()
        assert "shots_per_bit" not in builder_keys

    def test_generates_correct_number_of_circuits(
        self,
        two_qubit_circuit_problem: CircuitBuilderProblem,
    ) -> None:
        """Test that the builder generates the correct number of iteration circuits."""
        iqpe_circuit_builder = QdkIterativeQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)

        circuits = iqpe_circuit_builder.run(
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
            state_preparation=two_qubit_circuit_problem.state_prep,
        )

        assert len(circuits) == two_qubit_circuit_problem.num_bits

    def test_invalid_iteration_negative(self) -> None:
        """Test that _validate_iteration_inputs raises ValueError for negative iteration."""
        with pytest.raises(ValueError, match="iteration index -1 is outside the valid range"):
            _validate_iteration_inputs(iteration=-1, total_iterations=4)

        with pytest.raises(ValueError, match="iteration index 4 is outside the valid range"):
            _validate_iteration_inputs(iteration=4, total_iterations=4)

    def test_invalid_total_iterations_zero(self) -> None:
        """Test that _validate_iteration_inputs raises ValueError for total_iterations <= 0."""
        with pytest.raises(ValueError, match="total_iterations must be a positive integer"):
            _validate_iteration_inputs(iteration=0, total_iterations=0)

        with pytest.raises(ValueError, match="total_iterations must be a positive integer"):
            _validate_iteration_inputs(iteration=0, total_iterations=-1)

    def test_run_returns_circuits(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that IterativeQpeCircuitBuilder.run produces one circuit per phase bit."""
        builder = QdkIterativeQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        assert isinstance(circuits, list)
        assert len(circuits) == two_qubit_circuit_problem.num_bits
        for circuit in circuits:
            assert isinstance(circuit, Circuit)
            qsc_json = json.loads(circuit.get_qsharp_circuit().json())
            assert len(qsc_json["qubits"]) == two_qubit_circuit_problem.num_qubits
            # Ancilla qubit (q_0) has a measurement result
            assert qsc_json["qubits"][0]["numResults"] == 1

    def test_combined_iterations_returns_single_circuit(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """combine_iterations collapses the per-bit circuits into one adaptive circuit."""
        builder = QdkIterativeQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)
        builder.settings().set("combine_iterations", True)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        assert len(circuits) == 1
        assert circuits[0]._qsharp_factory.program is QSHARP_UTILS.CombinedIterationPhaseEstimation.RunFullIQPE

    def test_combined_iterations_builds_one_controlled_unitary_per_round(
        self, two_qubit_circuit_problem: CircuitBuilderProblem
    ) -> None:
        """Combined mode requests the same powers as the per-bit path, so power_strategy applies."""
        recorded_powers: list[int] = []

        class _PowerRecordingBuilder(QdkIterativeQpeCircuitBuilder):
            """Records the controlled power requested for each round."""

            def _create_controlled_circuit(self, qubit_hamiltonian, power):
                recorded_powers.append(power)
                return super()._create_controlled_circuit(qubit_hamiltonian, power)

        builder = _PowerRecordingBuilder(
            num_bits=two_qubit_circuit_problem.num_bits,
            unitary_builder=AlgorithmRef(
                "hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time
            ),
            controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set("combine_iterations", True)

        builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        num_bits = two_qubit_circuit_problem.num_bits
        assert recorded_powers == [2 ** (num_bits - k - 1) for k in range(num_bits)]

    @pytest.mark.parametrize("ancilla_counts", [(1, 0), (0, 1)])
    def test_combined_iterations_rejects_mismatched_ancillas(
        self, two_qubit_circuit_problem: CircuitBuilderProblem, monkeypatch, ancilla_counts: tuple[int, int]
    ) -> None:
        """Combined rounds must agree on the shared ancilla register size."""
        problem = two_qubit_circuit_problem
        builder = QdkIterativeQpeCircuitBuilder(num_bits=2, combine_iterations=True)
        circuit, _ = builder._create_controlled_circuit(problem.hamiltonian, 1)
        counts = iter(ancilla_counts)
        monkeypatch.setattr(builder, "_create_controlled_circuit", lambda *_: (circuit, next(counts)))

        with pytest.raises(
            ValueError,
            match=f"round 1 requires {ancilla_counts[0]}, but round 2 requires {ancilla_counts[1]}",
        ):
            builder.run(state_preparation=problem.state_prep, qubit_hamiltonian=problem.hamiltonian)

    def test_run_returns_circuits_four_qubit(self, four_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate circuit builder with a four-qubit Hamiltonian produces more circuits."""
        builder = QdkIterativeQpeCircuitBuilder(num_bits=four_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=four_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=four_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=four_qubit_circuit_problem.hamiltonian,
        )

        # Four-qubit problem has num_bits=6 vs two-qubit's num_bits=4
        assert len(circuits) == four_qubit_circuit_problem.num_bits
        assert len(circuits) == 6
        for circuit in circuits:
            qsc_json = json.loads(circuit.get_qsharp_circuit().json())
            assert len(qsc_json["qubits"]) == four_qubit_circuit_problem.num_qubits
            assert qsc_json["qubits"][0]["numResults"] == 1

    @pytest.mark.parametrize("iteration", [0, 1, 3])
    def test_run_specific_iteration(self, two_qubit_circuit_problem: CircuitBuilderProblem, iteration: int) -> None:
        """Validate that specifying num_iteration returns only that single circuit."""
        builder = QdkIterativeQpeCircuitBuilder(
            num_bits=two_qubit_circuit_problem.num_bits,
            num_iteration=iteration,
        )
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        assert len(circuits) == 1
        qsc_json = json.loads(circuits[0].get_qsharp_circuit().json())
        assert len(qsc_json["qubits"]) == two_qubit_circuit_problem.num_qubits
        assert qsc_json["qubits"][0]["numResults"] == 1

    def test_run_specific_iteration_out_of_range(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that num_iteration >= num_bits raises ValueError."""
        builder = QdkIterativeQpeCircuitBuilder(
            num_bits=two_qubit_circuit_problem.num_bits,
            num_iteration=two_qubit_circuit_problem.num_bits,  # equal to num_bits, out of range
        )

        with pytest.raises(ValueError, match="num_iteration"):
            builder.run(
                state_preparation=two_qubit_circuit_problem.state_prep,
                qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
            )

    def test_raises_error_for_qasm_only_state_prep(self) -> None:
        """Validate that passing a QASM-only state prep (no Q# op) raises RuntimeError."""
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ"], coefficients=[0.25, 0.5])
        qasm_str = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nry(1.2870) q[0];\ncx q[0], q[1];\n'
        state_prep = Circuit(qasm=qasm_str)

        builder = QdkIterativeQpeCircuitBuilder(num_bits=4)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=float(np.pi / 2)),
        )

        with pytest.raises(RuntimeError, match="Q# operations are not available"):
            builder.run(
                state_preparation=state_prep,
                qubit_hamiltonian=hamiltonian,
            )


class TestStandardQpeCircuitBuilder:
    """Tests for the QDK standard (QFT-based) phase estimation circuit builder."""

    def test_run_returns_single_circuit(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that QdkStandardQpeCircuitBuilder.run produces a single QPE circuit."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        assert isinstance(circuits, list)
        assert len(circuits) == 1
        assert isinstance(circuits[0], Circuit)

    def test_circuit_has_correct_qubit_count(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that the QPE circuit has ancilla + system qubits."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        qsc_json = json.loads(circuits[0].get_qsharp_circuit().json())
        num_system_qubits = two_qubit_circuit_problem.hamiltonian.num_qubits
        expected_total = two_qubit_circuit_problem.num_bits + num_system_qubits
        assert len(qsc_json["qubits"]) == expected_total

    def test_circuit_has_measurements_on_ancillas(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that ancilla qubits have measurement results."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=two_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=two_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
        )

        qsc_json = json.loads(circuits[0].get_qsharp_circuit().json())
        # Each ancilla qubit should have a measurement
        for i in range(two_qubit_circuit_problem.num_bits):
            assert qsc_json["qubits"][i]["numResults"] == 1

    def test_run_four_qubit(self, four_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate circuit builder works with a four-qubit Hamiltonian."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=four_qubit_circuit_problem.num_bits)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=four_qubit_circuit_problem.evolution_time),
        )

        circuits = builder.run(
            state_preparation=four_qubit_circuit_problem.state_prep,
            qubit_hamiltonian=four_qubit_circuit_problem.hamiltonian,
        )

        assert len(circuits) == 1
        qsc_json = json.loads(circuits[0].get_qsharp_circuit().json())
        num_system_qubits = four_qubit_circuit_problem.hamiltonian.num_qubits
        expected_total = four_qubit_circuit_problem.num_bits + num_system_qubits
        assert len(qsc_json["qubits"]) == expected_total

    def test_invalid_num_bits_raises_error(self, two_qubit_circuit_problem: CircuitBuilderProblem) -> None:
        """Validate that num_bits <= 0 raises ValueError."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=0)

        with pytest.raises(ValueError, match="num_bits must be a positive integer"):
            builder.run(
                state_preparation=two_qubit_circuit_problem.state_prep,
                qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
            )

    @pytest.mark.parametrize("compute_capacity", [0, -2])
    def test_invalid_compute_capacity_raises_error(
        self, two_qubit_circuit_problem: CircuitBuilderProblem, compute_capacity: int
    ) -> None:
        """Validate that compute_capacity must be -1 or positive."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=2, compute_capacity=compute_capacity)

        with pytest.raises(ValueError, match="compute_capacity must be -1 or a positive integer"):
            builder.run(
                state_preparation=two_qubit_circuit_problem.state_prep,
                qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
            )

    @pytest.mark.parametrize("compute_capacity", [-1, 2])
    def test_compute_capacity_reaches_qsharp(
        self, two_qubit_circuit_problem: CircuitBuilderProblem, compute_capacity: int
    ) -> None:
        """Forward the capacity and warn once per circuit when placement and caching are enabled."""
        builder = QdkStandardQpeCircuitBuilder(num_bits=2, compute_capacity=compute_capacity)
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=two_qubit_circuit_problem.evolution_time),
        )

        warnings: list[str] = []
        with patch.object(Logger, "warn", warnings.append):
            (circuit,) = builder.run(
                state_preparation=two_qubit_circuit_problem.state_prep,
                qubit_hamiltonian=two_qubit_circuit_problem.hamiltonian,
            )

        assert circuit._qsharp_factory.parameter["computeCapacity"] == compute_capacity
        assert sum("estimate_caching=False" in message for message in warnings) == (1 if compute_capacity > 0 else 0)

    def test_sine_phase_state_amplitudes(self) -> None:
        """The sine window puts sin(pi (t + 1) / (2^b + 1)) on the register value t, with ancillas[0] as the MSB."""
        num_bits = 3
        builder = QdkStandardQpeCircuitBuilder(num_bits=num_bits)
        builder.settings().set("phase_state", "sine")
        state = np.array(
            dump_operation_on_state(builder._phase_state_op(num_bits), num_bits, context=get_qsharp_context())
        )

        expected = np.sin(np.pi * (np.arange(2**num_bits) + 1) / (2**num_bits + 1))
        np.testing.assert_allclose(state, expected / np.linalg.norm(expected), atol=1e-10)

    def test_raises_error_for_qasm_only_state_prep(self) -> None:
        """Validate that passing a QASM-only state prep (no Q# op) raises RuntimeError."""
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ"], coefficients=[0.25, 0.5])
        qasm_str = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nry(1.2870) q[0];\ncx q[0], q[1];\n'
        state_prep = Circuit(qasm=qasm_str)

        builder = QdkStandardQpeCircuitBuilder(num_bits=4)
        builder.settings().set(
            "controlled_circuit_mapper",
            AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
        )
        builder.settings().set(
            "unitary_builder",
            AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=float(np.pi / 2)),
        )

        with pytest.raises(RuntimeError, match="Q# operations are not available"):
            builder.run(
                state_preparation=state_prep,
                qubit_hamiltonian=hamiltonian,
            )

    def test_name(self) -> None:
        """Validate that the builder returns the correct name."""
        builder = QdkStandardQpeCircuitBuilder()
        assert builder.name() == "qdk_standard"
        assert builder.type_name() == "qpe_circuit_builder"


def _stub_nested(
    builder: QdkStandardQpeCircuitBuilder | QdkIterativeQpeCircuitBuilder,
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_qubits: int,
    num_system_qubits: int,
    num_gradient_qubits: int = 0,
) -> tuple[Mock, Mock]:
    """Swap the builder's nested algorithms for mocks whose unitary has the given widths."""
    unitary_builder = Mock()
    unitary_builder.run.return_value = UnitaryRepresentation(
        Mock(spec=UnitaryContainer, num_qubits=num_qubits, num_system_qubits=num_system_qubits)
    )
    circuit_mapper = Mock()
    circuit_mapper.run.return_value = Mock(
        spec=Circuit,
        _qsharp_op=object(),
        num_qubits=1 + num_qubits,
        metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_qubits),
    )
    nested = {"unitary_builder": unitary_builder, "controlled_circuit_mapper": circuit_mapper}
    monkeypatch.setattr(builder, "_create_nested", nested.__getitem__)
    return unitary_builder, circuit_mapper


def test_controlled_circuit_uses_system_and_callable_widths(monkeypatch: pytest.MonkeyPatch) -> None:
    """QPE takes the system width from the unitary and the work register from the mapper."""
    builder = QdkStandardQpeCircuitBuilder(num_bits=2)
    unitary_builder, circuit_mapper = _stub_nested(builder, monkeypatch, num_qubits=5, num_system_qubits=3)
    circuit_mapper.run.return_value.num_qubits = 9
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)

    circuit, num_ancilla_qubits = builder._create_controlled_circuit(model, power=1)

    unitary_builder.run.assert_called_once_with(model)
    assert circuit is circuit_mapper.run.return_value
    assert num_ancilla_qubits == 5
    assert builder._num_system_qubits(model, unitary_builder.run.return_value) == 3


@pytest.mark.parametrize("builder_class", [QdkStandardQpeCircuitBuilder, QdkIterativeQpeCircuitBuilder])
def test_qubit_operator_system_width_is_its_qubit_count(
    monkeypatch: pytest.MonkeyPatch,
    builder_class: type[QdkStandardQpeCircuitBuilder | QdkIterativeQpeCircuitBuilder],
) -> None:
    """A QubitOperator still sets the system width, even if its unitary's container does not say which are ancillas."""
    builder = builder_class(num_bits=1)
    _stub_nested(builder, monkeypatch, num_qubits=3, num_system_qubits=3)
    widths: list[tuple[int, int]] = []
    monkeypatch.setattr(builder, "_create_circuit_from_qsharp_op", lambda *args: widths.append(args[-2:]))

    builder._run_impl(Mock(_qsharp_op=object()), QubitOperator(["ZZ"], np.array([1.0])))

    assert widths == [(2, 1)]


@pytest.mark.parametrize("builder_class", [QdkStandardQpeCircuitBuilder, QdkIterativeQpeCircuitBuilder])
def test_model_unitary_is_built_once_per_power(
    monkeypatch: pytest.MonkeyPatch,
    builder_class: type[QdkStandardQpeCircuitBuilder | QdkIterativeQpeCircuitBuilder],
) -> None:
    """QPE builds a model's unitary once for each controlled power and takes the system width from it."""
    builder = builder_class(num_bits=3)
    unitary_builder, _ = _stub_nested(builder, monkeypatch, num_qubits=5, num_system_qubits=3)
    widths: list[tuple[int, int]] = []
    monkeypatch.setattr(builder, "_create_circuit_from_qsharp_op", lambda *args: widths.append(args[-2:]))
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)

    builder._run_impl(Mock(_qsharp_op=object()), model)

    assert unitary_builder.run.call_count == 3
    assert set(widths) == {(3, 2)}


@pytest.mark.parametrize("num_ancilla_qubits", [0, 2])
def test_combined_model_unitary_uses_resolved_widths(monkeypatch: pytest.MonkeyPatch, num_ancilla_qubits: int) -> None:
    """Combined IQPE resolves a model's register widths once per power without materializing it."""
    builder = QdkIterativeQpeCircuitBuilder(num_bits=3, combine_iterations=True, mid_shots=5)
    unitary_builder, circuit_mapper = _stub_nested(
        builder, monkeypatch, num_qubits=3 + num_ancilla_qubits, num_system_qubits=3
    )
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)
    state_preparation = Mock(spec=Circuit, num_qubits=3, _qsharp_op=object(), metadata=CircuitMetadata())

    circuits = builder.run(state_preparation=state_preparation, qubit_hamiltonian=model)

    assert unitary_builder.run.call_args_list == [call(model)] * 3
    assert unitary_builder.settings().update.call_args_list == [call("power", power) for power in (4, 2, 1)]
    assert circuit_mapper.run.call_count == 3
    assert len(circuits) == 1
    parameters = circuits[0]._qsharp_factory.parameter
    assert parameters["systems"] == [1, 2, 3]
    assert parameters["numAncillaQubits"] == num_ancilla_qubits
    assert parameters["controlledUnitary"] == [circuit_mapper.run.return_value._qsharp_op] * 3
    assert parameters["statePrep"] is state_preparation._qsharp_op
    assert parameters["midShots"] == 5


@pytest.mark.parametrize("state_prep_gradient", [0, 2])
def test_combined_iqpe_shares_the_unitary_gradient(monkeypatch: pytest.MonkeyPatch, state_prep_gradient: int) -> None:
    """Combined IQPE shares the rounds' gradient instead of counting it as an ancilla."""
    builder = QdkIterativeQpeCircuitBuilder(num_bits=2, combine_iterations=True)
    _stub_nested(builder, monkeypatch, num_qubits=6, num_system_qubits=3, num_gradient_qubits=2)
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)
    state_preparation = Mock(
        spec=Circuit,
        num_qubits=3 + state_prep_gradient,
        _qsharp_op=object(),
        metadata=CircuitMetadata(num_phase_gradient_ancillas=state_prep_gradient),
    )

    (circuit,) = builder.run(state_preparation=state_preparation, qubit_hamiltonian=model)

    parameters = circuit._qsharp_factory.parameter
    assert parameters["numAncillaQubits"] == 1
    assert parameters["numSharedAncillas"] == 2
    assert parameters["prepareSharedOp"] is QSHARP_UTILS.PhaseGradient.PreparePhaseGradientState
    assert parameters["unitaryUsesShared"] is True
    assert parameters["statePrepUsesShared"] is bool(state_prep_gradient)


@pytest.mark.parametrize("system_widths", [(3, 4), (4, 3)])
def test_combined_model_unitary_rejects_mismatched_system_widths(
    monkeypatch: pytest.MonkeyPatch, system_widths: tuple[int, int]
) -> None:
    """Combined rounds must agree on the model's system width even when ancilla counts match."""
    builder = QdkIterativeQpeCircuitBuilder(num_bits=2, combine_iterations=True)
    unitary_builder, circuit_mapper = _stub_nested(builder, monkeypatch, num_qubits=5, num_system_qubits=3)
    unitary_builder.run.side_effect = [
        UnitaryRepresentation(Mock(spec=UnitaryContainer, num_qubits=width + 2, num_system_qubits=width))
        for width in system_widths
    ]
    circuit_mapper.run.side_effect = [
        Mock(spec=Circuit, _qsharp_op=object(), num_qubits=width + 3, metadata=CircuitMetadata())
        for width in system_widths
    ]
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)

    with pytest.raises(
        ValueError, match=f"round 1 requires {system_widths[0]}, but round 2 requires {system_widths[1]}"
    ):
        builder.run(state_preparation=Mock(spec=Circuit), qubit_hamiltonian=model)


def test_combined_model_unitary_validates_state_preparation_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """The state preparation must fit the model's system register, not the unitary's total width."""
    builder = QdkIterativeQpeCircuitBuilder(num_bits=2, combine_iterations=True)
    _stub_nested(builder, monkeypatch, num_qubits=5, num_system_qubits=3)
    model = FermiHubbardModelHamiltonianDescription(LatticeGeometry.chain(3), t=1.0, u=4.0)
    state_preparation = Mock(spec=Circuit, num_qubits=4, _qsharp_op=object(), metadata=CircuitMetadata())

    with pytest.raises(ValueError, match="State preparation acts on 4 qubits but phase estimation applies it to 3"):
        builder.run(state_preparation=state_preparation, qubit_hamiltonian=model)
