"""Tests for the non-controlled PauliSequenceMapper in QDK/Chemistry."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import json

import numpy as np
import pytest
import scipy
from qdk import TargetProfile

try:
    from qdk._native import Circuit as QdkCircuitType
except ImportError:
    from qsharp._native import Circuit as QdkCircuitType


from qdk_chemistry.algorithms import create
from qdk_chemistry.algorithms.circuit_mapper.pauli_sequence_mapper import (
    PauliSequenceMapper,
)
from qdk_chemistry.algorithms.phase_estimation.circuit_builder.standard_builder import QdkStandardQpeCircuitBuilder
from qdk_chemistry.data import AlgorithmRef, LayeredPartition, QubitOperator
from qdk_chemistry.data.circuit import Circuit
from qdk_chemistry.data.unitary_representation.base import UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)
from qdk_chemistry.plugins.qiskit import QDK_CHEMISTRY_HAS_QISKIT
from qdk_chemistry.utils.qsharp import create_qsharp_context, use_qsharp_context

from .reference_tolerances import float_comparison_absolute_tolerance, float_comparison_relative_tolerance

if QDK_CHEMISTRY_HAS_QISKIT:
    from qiskit.quantum_info import Operator


@pytest.fixture
def simple_unitary() -> UnitaryRepresentation:
    """Create a simple UnitaryRepresentation for testing."""
    container = PauliProductFormulaContainer(
        step_terms=[
            ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.5),
            ExponentiatedPauliTerm(pauli_term={1: "Z"}, angle=0.25),
        ],
        step_reps=2,
        num_qubits=2,
    )
    return UnitaryRepresentation(container=container)


class TestPauliSequenceMapperNonControlled:
    """Tests for the non-controlled PauliSequenceMapper class."""

    def test_name_and_type_name(self):
        """Test mapper identity methods."""
        mapper = PauliSequenceMapper()

        assert mapper.name() == "pauli_sequence"
        assert mapper.type_name() == "circuit_mapper"

    def test_run_builds_regular_unitary_circuit(self, simple_unitary):
        """Test run() builds a regular (non-controlled) unitary circuit."""
        mapper = PauliSequenceMapper()

        circuit = mapper.run(simple_unitary)

        assert isinstance(circuit, Circuit)
        assert isinstance(circuit.get_qsharp_circuit(), QdkCircuitType)

        qsc_json = json.loads(circuit.get_qsharp_circuit().json())
        num_qubits = len(qsc_json["qubits"])
        assert num_qubits == 2

    @pytest.mark.parametrize("compute_capacity", [0, -2])
    def test_invalid_compute_capacity(self, simple_unitary, compute_capacity):
        """Reject invalid capacities before producing a Q# circuit."""
        mapper = create("circuit_mapper", "pauli_sequence", compute_capacity=compute_capacity)
        with pytest.raises(ValueError, match="compute_capacity must be -1 or a positive integer"):
            mapper.run(simple_unitary)

    @pytest.mark.parametrize(
        ("settings", "expected_split"),
        [({}, (2, 0)), ({"compute_capacity": 1}, (1, 1)), ({"compute_capacity": 2}, (2, 0))],
    )
    def test_compute_capacity_places_qubits_in_memory(self, simple_unitary, settings, expected_split):
        """Only a capacity below the two-qubit system width should require memory."""
        pytest.importorskip("qdk.qre")
        circuit = create("circuit_mapper", "pauli_sequence", **settings).run(simple_unitary)
        trace = circuit.get_qre_application().get_trace()
        assert (trace.compute_qubits, trace.memory_qubits or 0) == expected_split

    @pytest.mark.parametrize("repetitions", [0, 1, 2, 4, 100])
    @pytest.mark.parametrize("capacity", [1, 2, 3])
    @pytest.mark.parametrize("endpoints", [False, True])
    @pytest.mark.parametrize("variant", [0, 1, 2, 3])
    def test_repeated_memory_traffic(
        self, qsharp_test_context, qsharp_test_utils, repetitions, capacity, endpoints, variant
    ):
        """Repeated Pauli traffic matches unrolling, including its functors and endpoints."""
        operation = qsharp_test_utils.LoopTests.TestPauliTraffic
        args = (repetitions, capacity, endpoints, variant)
        actual = qsharp_test_context.logical_counts(operation, *args, False)
        expected = qsharp_test_context.logical_counts(operation, *args, True)
        for key in ("readFromMemoryCount", "writeToMemoryCount"):
            assert actual.get(key, 0) == expected.get(key, 0)

    def test_layered_controlled_pauli_traffic(self, qsharp_test_context, qsharp_test_utils):
        """A prefix touching the first layer must not hide misses on subsequent steps."""
        operation = qsharp_test_utils.LoopTests.TestLayeredPauliTraffic
        actual = qsharp_test_context.logical_counts(operation, False)
        expected = qsharp_test_context.logical_counts(operation, True)
        for key in ("readFromMemoryCount", "writeToMemoryCount"):
            assert actual[key] == expected[key] > 0

    @pytest.mark.parametrize("mapper", ["pauli_sequence", "cswap_pauli_sequence"])
    @pytest.mark.parametrize(("capacity", "outer_placement"), [(-1, False), (2, False), (-1, True)])
    def test_phased_layer_memory_traffic(
        self, qsharp_test_context, qsharp_test_utils, mapper, capacity, outer_placement
    ):
        """Only placement needs every scratch access; otherwise estimate one representative layer."""
        hamiltonian = QubitOperator(
            ["IIZ", "IZI", "ZII"], np.ones(3), term_partition=LayeredPartition(strategy="test", groups=(((0, 1, 2),),))
        )
        builder = QdkStandardQpeCircuitBuilder(
            num_bits=3,
            compute_capacity=capacity,
            unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "trotter", time=0.125, num_divisions=1),
            controlled_circuit_mapper=AlgorithmRef(
                "controlled_circuit_mapper", mapper, use_hamming_weight_phasing=True, placement_enabled=outer_placement
            ),
        )
        terms = [ExponentiatedPauliTerm({i: "Z"}, 0.125) for i in range(3)]
        expanded = PauliProductFormulaContainer(terms * 4, 1, 3, layer_offsets=(0, 3, 6, 9, 12))
        with use_qsharp_context(qsharp_test_context):
            compact, _ = builder._create_controlled_circuit(hamiltonian, power=4)
            reference = create("controlled_circuit_mapper", mapper, use_hamming_weight_phasing=True).run(
                UnitaryRepresentation(expanded)
            )
        operation = qsharp_test_utils.LoopTests.TestPhasedLayerTraffic
        trace_capacity = 2 if outer_placement else capacity
        actual = qsharp_test_context.logical_counts(
            operation, compact._qsharp_op, trace_capacity, 4 if trace_capacity > 0 else 1
        )
        expected = qsharp_test_context.logical_counts(operation, reference._qsharp_op, trace_capacity, 4)
        assert actual["rotationCount"] == expected["rotationCount"] > 0
        if trace_capacity > 0:
            for key in ("readFromMemoryCount", "writeToMemoryCount"):
                assert actual[key] == expected[key] > 0

    def test_loop_adjoint_reverses_indices(self, qsharp_test_utils):
        """Reversing X and a CNOT it controls changes the second output bit."""
        operation = qsharp_test_utils.LoopTests.TestLoopAdjointOrder
        assert operation(False) == operation(True)

    @pytest.mark.parametrize("repetitions", [0, 1, 2, 4, 8])
    @pytest.mark.parametrize("warmup", [1, 2])
    @pytest.mark.parametrize("variant", [0, 1, 2, 3])
    @pytest.mark.parametrize("adjoint_only", [False, True])
    def test_loop_warms_before_extrapolation(
        self, qsharp_test_context, qsharp_test_utils, repetitions, warmup, variant, adjoint_only
    ):
        """Both loop helpers warm placement before extrapolating forward or reverse traffic."""
        operation = qsharp_test_utils.LoopTests.TestLoopTraffic
        args = (repetitions, warmup, 1, variant, adjoint_only)
        actual = qsharp_test_context.logical_counts(operation, *args, False)
        expected = qsharp_test_context.logical_counts(operation, *args, True)
        for key in ("readFromMemoryCount", "writeToMemoryCount"):
            assert actual.get(key, 0) == expected.get(key, 0)
        if repetitions - warmup == 1:
            assert actual["rotationDepth"] == expected["rotationDepth"]

    @pytest.mark.parametrize("factory", [False, True])
    def test_repeated_utility_compatibility(self, qsharp_test_context, qsharp_test_utils, factory):
        """Released cache-name arguments still produce the requested repetitions."""
        operation = qsharp_test_utils.LoopTests.TestRepeatedCompatibility
        actual = qsharp_test_context.logical_counts(operation, factory, False)
        expected = qsharp_test_context.logical_counts(operation, factory, True)
        assert actual == expected

    @pytest.mark.parametrize("psp", [False, True])
    def test_direct_trace_repetition_preserves_dynamic_placement(self, qsharp_test_utils, psp):
        """Dynamic placement must see the repeated qubit accesses, not scaled cold misses."""
        qre = pytest.importorskip("qdk.qre")
        applications = pytest.importorskip("qdk.qre.application")
        instructions = pytest.importorskip("qdk.qre.instruction_ids")
        operation = qsharp_test_utils.LoopTests.TestRepeatedTrace
        placement = qre.DynamicMemoryCompute(compute_capacity_percentage=0.5)
        counts = []
        for unroll in (False, True):
            app = applications.QSharpApplication(operation, (psp, unroll), use_trace_backend=True)
            trace = placement.transform(app.get_trace())
            assert trace is not None
            counts.append(trace.gate_counts)
        actual, expected = counts
        for gate in (instructions.READ_FROM_MEMORY, instructions.WRITE_TO_MEMORY):
            assert actual.get(gate, 0) == expected[gate] > 0

    @pytest.mark.skipif(not QDK_CHEMISTRY_HAS_QISKIT, reason="Qiskit not available.")
    def test_unitary_circuit_matrix(self, simple_unitary):
        """Test that the constructed unitary circuit has the expected matrix."""
        mapper = PauliSequenceMapper()
        circuit = mapper.run(simple_unitary)

        container = simple_unitary.get_container()
        angle_x = container.step_terms[0].angle
        angle_z = container.step_terms[1].angle

        pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
        pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
        identity = np.eye(2, dtype=complex)
        x_0 = np.kron(identity, pauli_x)
        z_1 = np.kron(pauli_z, identity)

        u_step = scipy.linalg.expm(-1j * angle_z * z_1) @ scipy.linalg.expm(-1j * angle_x * x_0)
        expected_matrix = np.linalg.matrix_power(u_step, container.step_reps)

        qc = circuit.get_qiskit_circuit()
        actual_matrix = Operator(qc).data

        assert np.allclose(
            actual_matrix,
            expected_matrix,
            atol=float_comparison_absolute_tolerance,
            rtol=float_comparison_relative_tolerance,
        )


@pytest.mark.skipif(not QDK_CHEMISTRY_HAS_QISKIT, reason="Qiskit not available.")
@pytest.mark.parametrize("profile", [TargetProfile.Base, TargetProfile.Adaptive_RIF])
@pytest.mark.parametrize("variant", ["uncontrolled", "pauli_sequence"])
def test_fused_formula_matrix(profile: TargetProfile, variant: str) -> None:
    """Fused endpoints execute once and retain identity phases under control."""
    xx = ExponentiatedPauliTerm({0: "X", 1: "X"}, 0.13)
    yy = ExponentiatedPauliTerm({0: "Y", 1: "Y"}, -0.21)
    phase = ExponentiatedPauliTerm({}, 0.07)
    terms = [xx, yy, phase, ExponentiatedPauliTerm({0: "Z"}, 0.32), phase, yy, xx]
    formula = PauliProductFormulaContainer(terms, 3, 2, group_offsets=(0, 3, 4, 7), layer_offsets=(0, 1, 3, 4, 6, 7))
    with use_qsharp_context(create_qsharp_context(profile)):
        mapper = (
            create("circuit_mapper", "pauli_sequence")
            if variant == "uncontrolled"
            else create("controlled_circuit_mapper", variant, control_indices=[2], target_indices=[0, 1])
        )
        actual = Operator(
            mapper.run(UnitaryRepresentation(formula.fuse_boundaries(atol=0.0))).get_qiskit_circuit()
        ).data
    axes = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    expected = np.eye(4 if variant == "uncontrolled" else 8, dtype=complex)
    for term in terms * 3:
        generator = np.kron(axes[term.pauli_term.get(1, "I")], axes[term.pauli_term.get(0, "I")])
        if variant != "uncontrolled":
            generator = np.kron(np.diag([0, 1]), generator)
        expected = scipy.linalg.expm(-1j * term.angle * generator) @ expected
    if variant == "uncontrolled":
        pivot = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
        actual *= expected[pivot] / actual[pivot]  # QIR may omit the circuit-global phase.
    else:
        actual /= actual[0, 0]  # Control-off amplitude fixes global phase, not relative phase.
    np.testing.assert_allclose(
        actual, expected, atol=float_comparison_absolute_tolerance, rtol=float_comparison_relative_tolerance
    )
