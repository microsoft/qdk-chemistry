"""Tests for the LCU block encoding builder and LCU container."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import math
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from qdk.test_utils import dump_operation_on_state

from qdk_chemistry.algorithms import registry
from qdk_chemistry.algorithms.circuit_mapper.psp_mapper import PSPMapper
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.block_encoding.lcu import LCUBuilder
from qdk_chemistry.data import AlgorithmRef, QubitOperator
from qdk_chemistry.data.qubit_operator.containers.sparse_pauli_decomposition import SparsePauliTerms
from qdk_chemistry.data.unitary_representation.base import UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.block_encoding import BlockEncodingContainer, LCUContainer
from qdk_chemistry.data.unitary_representation.containers.quantum_walk import LCUWalkContainer
from qdk_chemistry.utils.qsharp import get_qsharp_context, use_qsharp_context

from .reference_tolerances import (
    float_comparison_absolute_tolerance,
    float_comparison_relative_tolerance,
)


def _lcu_container() -> LCUContainer:
    """Build a small LCU block encoding to wrap in a walk operator."""
    hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ"], coefficients=np.array([0.25, 0.5]))
    return LCUBuilder().run(hamiltonian).get_container()


def _reverse_bits(value: int, num_bits: int) -> int:
    """Reverse the bit order of *value* within a *num_bits* field."""
    reversed_value = 0
    for bit in range(num_bits):
        reversed_value |= ((value >> bit) & 1) << (num_bits - 1 - bit)
    return reversed_value


def _block_encoding_action(circuit, num_system_qubits: int, system_amplitudes: np.ndarray) -> np.ndarray:
    r"""Apply ``circuit`` to :math:`|\psi\rangle|0\rangle_\mathrm{anc}` and project back on the ancillas.

    Returns :math:`(\langle 0|_\mathrm{anc} \otimes I) B[H] (|0\rangle_\mathrm{anc} \otimes I) |\psi\rangle`,
    which the block encoding identity makes :math:`H |\psi\rangle / \lambda`.

    ``PSPMapper`` lays the register out as ``[system | ancilla]`` while
    :func:`dump_operation_on_state` numbers basis states big-endian, so the system register takes
    the high bits and its own index runs the other way -- hence the bit reversal on both ends.
    """
    stride = 2 ** (circuit.num_qubits - num_system_qubits)
    dimension = 2**num_system_qubits

    initial_state = [0.0] * ((dimension - 1) * stride + 1)
    for index, amplitude in enumerate(system_amplitudes):
        initial_state[_reverse_bits(index, num_system_qubits) * stride] = amplitude

    statevector = dump_operation_on_state(
        circuit._qsharp_op, circuit.num_qubits, initial_state, context=get_qsharp_context()
    )
    return np.array([statevector[_reverse_bits(index, num_system_qubits) * stride] for index in range(dimension)])


def _assert_block_encodes(circuit, hamiltonian: QubitOperator, coefficients: np.ndarray, atol: float) -> None:
    r"""Check :math:`\langle 0|_\mathrm{anc} B[H] |0\rangle_\mathrm{anc} = H/\lambda` up to a global sign."""
    num_system_qubits = hamiltonian.num_qubits
    dimension = 2**num_system_qubits
    expected_block = hamiltonian.to_matrix() / np.sum(np.abs(coefficients))
    for system_state in [*np.eye(dimension), np.full(dimension, 1.0 / math.sqrt(dimension))]:
        actual = _block_encoding_action(circuit, num_system_qubits, system_state)
        expected = expected_block @ system_state
        assert np.abs(actual.imag).max() <= atol, f"unexpected phase in {actual}"
        sign = 1.0 if np.vdot(actual, expected).real >= 0.0 else -1.0
        assert np.allclose(sign * actual, expected, rtol=0.0, atol=atol), (
            f"block encoding failed on {system_state}: got {sign * actual}, expected {expected}"
        )


class TestLCUBuilder:
    """Tests for the LCU block encoding builder algorithm."""

    def test_basic_construction(self):
        """Test that the block encoding builder produces an LCUContainer from a simple Hamiltonian."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder()
        result = builder.run(hamiltonian)

        container = result.get_container()
        assert isinstance(container, LCUContainer)
        assert isinstance(container, BlockEncodingContainer)
        assert container.type == "lcu"
        assert container.num_qubits == 3  # 2 system + 1 select
        assert len(container.select.controlled_operations) == 2
        assert all(s in (1, -1) for s in container.select.phases)

    def test_num_select_qubits(self):
        """Test correct computation of select qubit count."""
        # 2 terms -> 1 select qubit
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder()
        result = builder.run(hamiltonian)
        assert result.get_container().num_prepare_ancillas == 1

        # 3 terms -> 2 select qubits (ceil(log2(3)) = 2)
        hamiltonian3 = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, 0.5, 0.1]),
        )
        builder3 = LCUBuilder()
        result3 = builder3.run(hamiltonian3)
        assert result3.get_container().num_prepare_ancillas == 2

        # A below-threshold term is dropped from PREPARE and SELECT, so it does not widen the register.
        roundoff = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=np.array([0.25, 0.5, 1e-17]))
        container = LCUBuilder().run(roundoff).get_container()
        assert container.num_prepare_ancillas == 1
        assert len(container.select.controlled_operations) == 2

        single = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=np.array([0.25, 1e-12, 1e-17]))
        container = LCUBuilder().run(single).get_container()
        assert container.num_prepare_ancillas == 0
        assert [op.operation for op in container.select.controlled_operations] == ["XX"]

    @pytest.mark.parametrize("sparse", [False, True])
    @pytest.mark.parametrize("quantum_walk", [False, True])
    @pytest.mark.parametrize("coefficients", [[6e-13, 6e-13], [1e-12, -1e-12]])
    def test_rejects_all_filtered_terms(self, sparse: bool, quantum_walk: bool, coefficients: list[float]) -> None:
        """A positive raw L1 norm does not make an empty filtered Hamiltonian encodable."""
        hamiltonian = (
            QubitOperator.from_sparse_terms(2, [{0: "X"}, {1: "Z"}], np.array(coefficients))
            if sparse
            else QubitOperator(["IX", "ZI"], np.array(coefficients))
        )
        with pytest.raises(ValueError, match="non-empty Hamiltonian after coefficient filtering"):
            LCUBuilder(quantum_walk=quantum_walk).run(hamiltonian)

    def test_sparse_labels_are_materialized_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sizing, PREPARE and SELECT reuse the same retained labels instead of expanding them repeatedly."""
        hamiltonian = QubitOperator.from_sparse_terms(
            1000, [{0: "X"}, {999: "Z"}, {2: "Y"}], np.array([0.25, 0.5, 1e-17])
        )
        label_reads: list[int] = []
        original = SparsePauliTerms.__getitem__

        def track_label(terms: SparsePauliTerms, index: int) -> str:
            """Record each full-width label expansion."""
            label_reads.append(index)
            return original(terms, index)

        monkeypatch.setattr(SparsePauliTerms, "__getitem__", track_label)
        container = LCUBuilder().run(hamiltonian).get_container()
        assert label_reads == [0, 1]
        assert container.num_prepare_ancillas == 1
        assert [op.operation for op in container.select.controlled_operations] == ["I" * 999 + "X", "Z" + "I" * 999]

    def test_lcu_builder_registered_in_registry(self):
        """Verify block encoding builder is accessible via the registry."""
        builder = registry.create("hamiltonian_unitary_builder", "lcu")
        assert isinstance(builder, LCUBuilder)
        assert builder.name() == "lcu"

    def test_prepare_statevector_encodes_normalized_coefficients(self):
        """Verify PREPARE wavefunction amplitudes are sqrt(|alpha_j|/lambda) for each term.

        For H = 0.25*XX + 0.5*ZZ, lambda = 0.75,
        amplitudes = [sqrt(0.25/0.75), sqrt(0.5/0.75)].
        """
        coefficients = np.array([0.25, 0.5])
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ"], coefficients=coefficients)
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        lam = np.sum(np.abs(coefficients))
        expected_amplitudes = np.sqrt(np.abs(coefficients) / lam)

        actual_amplitudes = np.array(container.prepare.get_coefficients())
        assert np.allclose(
            actual_amplitudes,
            expected_amplitudes,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )

    def test_prepare_statevector_three_terms(self):
        """Verify PREPARE wavefunction amplitudes for 3 terms."""
        coefficients = np.array([0.25, -0.5, 0.3])
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=coefficients)
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        lam = np.sum(np.abs(coefficients))
        expected_amplitudes = np.sqrt(np.abs(coefficients) / lam)

        actual_amplitudes = np.array(container.prepare.get_coefficients())
        assert np.allclose(
            actual_amplitudes,
            expected_amplitudes,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )

    def test_select_operations_match_pauli_strings(self):
        """Verify SELECT controlled operations match the input Pauli strings."""
        pauli_strings = ["XI", "IZ", "XZ"]
        hamiltonian = QubitOperator(
            pauli_strings=pauli_strings,
            coefficients=np.array([0.3, 0.5, 0.2]),
        )
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        for i, op in enumerate(container.select.controlled_operations):
            assert op.operation == pauli_strings[i]
            assert op.ctrl_state == i

    def test_select_phases_match_coefficient_signs(self):
        """Verify SELECT phases encode coefficient signs correctly."""
        coefficients = np.array([0.3, -0.5, 0.2, -0.1])
        hamiltonian = QubitOperator(
            pauli_strings=["XI", "IZ", "XZ", "ZX"],
            coefficients=coefficients,
        )
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        expected_phases = np.sign(coefficients).astype(int)
        assert np.array_equal(container.select.phases, expected_phases)

    def test_quantum_walk_flag(self):
        """Verify quantum_walk setting produces LCUWalkContainer."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()
        assert isinstance(container, LCUWalkContainer)

        builder_no_walk = LCUBuilder()
        container_no_walk = builder_no_walk.run(hamiltonian).get_container()
        assert isinstance(container_no_walk, LCUContainer)
        assert not isinstance(container_no_walk, LCUWalkContainer)

    def test_rejects_zero_coefficients(self):
        """Verify LCUBuilder raises ValueError when all coefficients are zero."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.0, 0.0]),
        )
        builder = LCUBuilder()
        with pytest.raises(ValueError, match="non-empty Hamiltonian after coefficient filtering"):
            builder.run(hamiltonian)

    def test_rejects_l1_norm_below_tolerance(self) -> None:
        """The norm tolerance remains independent of per-coefficient filtering."""
        hamiltonian = QubitOperator(["XX", "ZZ"], np.array([0.25, 0.5]))
        builder = LCUBuilder()
        builder.settings().set("tolerance", 1.0)
        with pytest.raises(ValueError, match="L1 norm is too small"):
            builder.run(hamiltonian)

    @pytest.mark.parametrize("sparse", [False, True])
    @pytest.mark.parametrize("quantum_walk", [False, True])
    @pytest.mark.parametrize("retained_coefficients", [[2e-12], [2e-12, -4e-12]])
    def test_normalization_uses_retained_coefficients(
        self, sparse: bool, quantum_walk: bool, retained_coefficients: list[float]
    ) -> None:
        """Discarded coefficients contribute neither to PREPARE normalization nor to the quantum-walk scale."""
        labels = ["IX", "ZI"][: len(retained_coefficients)] + ["YI"] * 100
        coefficients = np.array(retained_coefficients + [6e-13] * 100)
        hamiltonian = (
            QubitOperator.from_sparse_terms(
                2, [LCUBuilder._pauli_label_to_map(label) for label in labels], coefficients
            )
            if sparse
            else QubitOperator(labels, coefficients)
        )
        container = LCUBuilder(quantum_walk=quantum_walk).run(hamiltonian).get_container()
        lcu = container.block_encoding if quantum_walk else container
        retained_norm = sum(abs(coefficient) for coefficient in retained_coefficients)
        expected_amplitudes = np.sqrt(np.abs(retained_coefficients) / retained_norm)
        np.testing.assert_allclose(
            lcu.prepare.get_coefficients(),
            expected_amplitudes,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )
        assert len(lcu.select.controlled_operations) == len(retained_coefficients)
        if quantum_walk:
            assert container.scale == pytest.approx(retained_norm, rel=float_comparison_relative_tolerance, abs=0.0)

    def test_norm_tolerance_uses_retained_coefficients(self) -> None:
        """A large discarded coefficient sum cannot bypass the retained Hamiltonian's minimum-norm check."""
        hamiltonian = QubitOperator(["IX"] + ["YI"] * 100, np.array([2e-12] + [6e-13] * 100))
        builder = LCUBuilder()
        builder.settings().set("tolerance", 3e-12)
        with pytest.raises(ValueError, match="L1 norm is too small"):
            builder.run(hamiltonian)

    def test_prepare_select_prepare_with_alias_sampling(self):
        """Verify alias sampling supplies its entangled scratch register to PREPARE."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, 0.5, 0.1]),
        )
        unitary = LCUBuilder().run(hamiltonian)
        mapper = registry.create(
            "circuit_mapper",
            "prepare_select_prepare",
            prepare=AlgorithmRef("state_prep", "alias_sampling", bits_precision=4),
        )

        circuit = mapper.run(unitary)
        assert circuit.num_qubits == 15
        context = get_qsharp_context()
        prepare, *_ = mapper.build_prep_ops(unitary.get_container())
        select, _ = mapper.build_select_ops(unitary.get_container())
        expected = context.logical_counts(
            context.code.QDKChemistry.Utils.PrepSelPrep.MakePrepSelPrepCircuit,
            prepare,
            select,
            2,
            2,
            13,
            0,
            1,
            False,
        )
        assert circuit.estimate().logical_counts == expected

    @pytest.mark.parametrize("cached", [True, False])
    @pytest.mark.parametrize(
        ("mapper_type", "rotations_per_step"), [("circuit_mapper", 1), ("controlled_circuit_mapper", 2)]
    )
    def test_powered_no_prepare_caches_standalone_select(
        self,
        mapper_type,
        rotations_per_step,
        cached,
        qsharp_test_context,
        qsharp_uncached_test_context,
        monkeypatch,
    ):
        """A powered zero-ancilla LCU counts every SELECT; only a caching context skips repetitions."""
        context = qsharp_test_context if cached else qsharp_uncached_test_context
        single = LCUBuilder().run(QubitOperator(["X"], np.array([1.0]))).get_container()
        power = 10
        unitary = UnitaryRepresentation(LCUContainer(prepare=None, select=single.select, power=power))
        select = context.code.QDKChemistry.TestUtils.PrepSelPrepTests.TestBudgetedSelect
        monkeypatch.setattr(PSPMapper, "build_select_ops", lambda _self, _container: (select, 1))
        with use_qsharp_context(context):
            circuit = registry.create(mapper_type, "prepare_select_prepare").run(unitary)
            assert circuit.estimate().logical_counts["rotationCount"] == power * rotations_per_step
            count_probe = context.code.QDKChemistry.TestUtils.PrepSelPrepTests.TestBudgetedSelectRepeatRotationCount
            expected_rotations = 2 if cached else power
            if mapper_type == "controlled_circuit_mapper":
                # The controlled Rz contributes two rotations to the logical counter per SELECT.
                expected_rotations *= 2
            context.logical_counts(count_probe, power, mapper_type == "controlled_circuit_mapper", expected_rotations)

    @pytest.mark.parametrize("mapper_type", ["circuit_mapper", "controlled_circuit_mapper"])
    def test_powered_select_accepts_object_phases(self, mapper_type):
        """Powered SELECT accepts the same integer signs in native and object arrays."""
        lcu = _lcu_container()
        counts = []
        for dtype in (int, object):
            select = replace(lcu.select, phases=np.array([1, -1], dtype=dtype))
            unitary = UnitaryRepresentation(LCUContainer(prepare=lcu.prepare, select=select, power=3))
            circuit = registry.create(mapper_type, "prepare_select_prepare").run(unitary)
            counts.append(circuit.estimate().logical_counts)
        assert counts[0] == counts[1]

    def test_alias_sampling_block_encodes_the_hamiltonian(self):
        r"""Verify :math:`\langle 0|_\mathrm{anc} B[H] |0\rangle_\mathrm{anc} = H/\lambda`."""
        coefficients = np.array([0.25, 0.5, 0.1])
        bits_precision = 4
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=coefficients)
        circuit = registry.create(
            "circuit_mapper",
            "prepare_select_prepare",
            prepare=AlgorithmRef("state_prep", "alias_sampling", bits_precision=bits_precision),
        ).run(LCUBuilder().run(hamiltonian))

        _assert_block_encodes(circuit, hamiltonian, coefficients, atol=2.0**-bits_precision)


class TestPSPMapperPrepareGuards:
    """Tests for PSPMapper's checks on the PREPARE circuit it is handed."""

    @staticmethod
    def _unitary():
        """Build a three-term LCU, whose PREPARE indexes two qubits."""
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=np.array([0.25, 0.5, 0.1]))
        return LCUBuilder().run(hamiltonian)

    @pytest.mark.parametrize("allocate_phase_gradient", [True, False])
    def test_qrom_prepare_uses_an_outside_phase_gradient(self, allocate_phase_gradient: bool):
        """QROM PREPARE always rotates through a gradient the caller prepares, declared at the tail."""
        prepare = AlgorithmRef(
            "state_prep", "qrom", rotation_bit_precision=4, allocate_phase_gradient=allocate_phase_gradient
        )
        circuit = registry.create("circuit_mapper", "prepare_select_prepare", prepare=prepare).run(self._unitary())

        assert circuit.metadata.num_phase_gradient_ancillas == 4
        assert circuit.num_qubits == 2 + 2 + 4

    @pytest.mark.parametrize(
        ("prepare", "warns"), [("alias_sampling", True), ("qrom", True), ("dense_pure_state", False)]
    )
    def test_table_lookup_prepare_warns_about_qir_export(self, prepare: str, warns: bool):
        """A table-lookup PREPARE warns that the block encoding cannot be exported to QIR yet."""
        mapper = registry.create(
            "circuit_mapper", "prepare_select_prepare", prepare=AlgorithmRef("state_prep", prepare)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mapper.run(self._unitary())

        qir_warnings = [w for w in caught if "QIR" in str(w.message)]
        assert len(qir_warnings) == int(warns)
        if warns:
            assert issubclass(qir_warnings[0].category, UserWarning)
            assert prepare in str(qir_warnings[0].message)


class TestPSPMapperSelectMethod:
    """Tests for the ``select_method`` setting."""

    _PAULIS = ("XX", "ZZ", "XZ", "YY", "ZI")
    _COEFFICIENTS = np.array([0.25, -0.5, 0.1, -0.3, 0.2])

    def test_defaults(self):
        """Defaults are unary_iteration SELECT and dense PREPARE; unknown methods are rejected."""
        settings = registry.create("circuit_mapper", "prepare_select_prepare").settings()
        assert settings.get("select_method") == "unary_iteration"
        assert settings.get("prepare").algorithm_name == "dense_pure_state"
        with pytest.raises(ValueError, match="select_method"):
            registry.create("circuit_mapper", "prepare_select_prepare", select_method="sparse")

    @pytest.mark.parametrize("num_terms", [1, 2, 3, 5])
    def test_unary_select_block_encodes_the_hamiltonian(self, num_terms: int):
        """The unary SELECT block-encodes H exactly."""
        coefficients = self._COEFFICIENTS[:num_terms]
        hamiltonian = QubitOperator(pauli_strings=list(self._PAULIS[:num_terms]), coefficients=coefficients)
        circuit = registry.create(
            "circuit_mapper",
            "prepare_select_prepare",
            select_method="unary_iteration",
            prepare=AlgorithmRef("state_prep", "dense_pure_state"),
        ).run(LCUBuilder().run(hamiltonian))
        _assert_block_encodes(circuit, hamiltonian, coefficients, atol=1e-10)

    def test_unary_select_with_alias_sampling_block_encodes_the_hamiltonian(self):
        """Unary SELECT with alias sampling block-encodes H within its precision."""
        bits_precision = 4
        coefficients = self._COEFFICIENTS[:3]
        hamiltonian = QubitOperator(pauli_strings=list(self._PAULIS[:3]), coefficients=coefficients)
        circuit = registry.create(
            "circuit_mapper",
            "prepare_select_prepare",
            select_method="unary_iteration",
            prepare=AlgorithmRef("state_prep", "alias_sampling", bits_precision=bits_precision),
        ).run(LCUBuilder().run(hamiltonian))
        _assert_block_encodes(circuit, hamiltonian, coefficients, atol=2.0**-bits_precision)


class TestLCUContainer:
    """Tests for the LCUContainer data class."""

    def test_lcu_container_serialization_roundtrip(self):
        """Test JSON serialization round-trip for LCUContainer."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, -0.5, 0.3]),
        )
        builder = LCUBuilder()
        result = builder.run(hamiltonian)
        container = result.get_container()

        # Round-trip through JSON
        json_data = container.to_json()
        restored = LCUContainer.from_json(json_data)

        assert restored.type == container.type
        assert restored.num_qubits == container.num_qubits
        assert restored.num_prepare_ancillas == container.num_prepare_ancillas
        assert np.array_equal(restored.select.phases, container.select.phases)
        assert [op.operation for op in restored.select.controlled_operations] == [
            op.operation for op in container.select.controlled_operations
        ]

    def test_unitary_representation_serialization_roundtrip(self):
        """Test JSON serialization round-trip via UnitaryRepresentation dispatch."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, -0.5, 0.3]),
        )
        builder = LCUBuilder()
        unitary_rep = builder.run(hamiltonian)

        # Serialize through UnitaryRepresentation
        json_data = unitary_rep.to_json()
        assert json_data["container_type"] == "lcu"

        # Deserialize through UnitaryRepresentation.from_json
        restored_rep = UnitaryRepresentation.from_json(json_data)
        restored_container = restored_rep.get_container()

        assert isinstance(restored_container, LCUContainer)
        assert isinstance(restored_container, BlockEncodingContainer)
        assert restored_container.type == "lcu"
        assert restored_container.num_qubits == unitary_rep.get_container().num_qubits
        assert restored_container.num_prepare_ancillas == unitary_rep.get_container().num_prepare_ancillas

    def test_serialization_preserves_statevector(self):
        """Verify that serialization preserves the PREPARE wavefunction coefficients."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, -0.5, 0.3]),
        )
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        json_data = container.to_json()
        restored = LCUContainer.from_json(json_data)

        original_coeffs = np.array(container.prepare.get_coefficients())
        restored_coeffs = np.array(restored.prepare.get_coefficients())
        assert np.allclose(
            restored_coeffs,
            original_coeffs,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )

    def test_hdf5_serialization_roundtrip(self):
        """Test HDF5 serialization round-trip for LCUContainer."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, -0.5, 0.3]),
        )
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as tmp:
            filename = tmp.name

        try:
            with h5py.File(filename, "w") as f:
                container.to_hdf5(f)

            with h5py.File(filename, "r") as f:
                restored = LCUContainer.from_hdf5(f)

            assert restored.type == container.type
            assert restored.power == container.power
            assert restored.num_prepare_ancillas == container.num_prepare_ancillas
            original_coeffs = np.array(container.prepare.get_coefficients())
            restored_coeffs = np.array(restored.prepare.get_coefficients())
            assert np.allclose(restored_coeffs, original_coeffs)
            assert np.array_equal(restored.select.phases, container.select.phases)
            assert len(restored.select.controlled_operations) == len(container.select.controlled_operations)
            for r_op, c_op in zip(
                restored.select.controlled_operations, container.select.controlled_operations, strict=False
            ):
                assert r_op.ctrl_state == c_op.ctrl_state
                assert r_op.operation == c_op.operation
        finally:
            Path(filename).unlink()

    def test_get_summary(self):
        """Test that get_summary returns a descriptive string."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder()
        container = builder.run(hamiltonian).get_container()

        summary = container.get_summary()
        assert "LCU Container" in summary
        assert "Power" in summary
        assert "Prepare" in summary
        assert "Select" in summary

    def test_lcu_walk_container_json_roundtrip(self):
        """Test JSON serialization round-trip for LCUWalkContainer."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, -0.5, 0.3]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()
        assert isinstance(container, LCUWalkContainer)

        json_data = container.to_json()
        restored = LCUWalkContainer.from_json(json_data)

        assert isinstance(restored, LCUWalkContainer)
        assert restored.power == container.power
        assert restored.block_encoding.power == container.block_encoding.power
        original_coeffs = np.array(container.block_encoding.prepare.get_coefficients())
        restored_coeffs = np.array(restored.block_encoding.prepare.get_coefficients())
        assert np.allclose(
            restored_coeffs,
            original_coeffs,
            atol=float_comparison_absolute_tolerance,
            rtol=float_comparison_relative_tolerance,
        )

    def test_lcu_walk_container_hdf5_roundtrip(self):
        """Test HDF5 serialization round-trip for LCUWalkContainer."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()

        with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as tmp:
            filename = tmp.name

        try:
            with h5py.File(filename, "w") as f:
                container.to_hdf5(f)

            with h5py.File(filename, "r") as f:
                restored = LCUWalkContainer.from_hdf5(f)

            assert isinstance(restored, LCUWalkContainer)
            assert restored.power == container.power
            original_coeffs = np.array(container.block_encoding.prepare.get_coefficients())
            restored_coeffs = np.array(restored.block_encoding.prepare.get_coefficients())
            assert np.allclose(
                restored_coeffs,
                original_coeffs,
                atol=float_comparison_absolute_tolerance,
                rtol=float_comparison_relative_tolerance,
            )
        finally:
            Path(filename).unlink()

    def test_lcu_walk_container_get_summary(self):
        """Test that LCUWalkContainer.get_summary returns a descriptive string."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()

        summary = container.get_summary()
        assert "LCU Walk Operator Container" in summary
        assert "Power" in summary
        assert "Block Encoding" in summary

    def test_walk_container_scale_equals_schatten_norm(self):
        """LCUWalkContainer scale should equal the Hamiltonian's Schatten (L1) norm."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ", "XZ"],
            coefficients=np.array([0.25, 0.5, 0.1]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()
        assert isinstance(container, LCUWalkContainer)
        assert np.isclose(
            container.scale,
            hamiltonian.schatten_norm,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )

    def test_walk_container_eigenvalue_from_phase(self):
        """LCUWalkContainer eigenvalue_from_phase recovers E = λ·cos(2πφ)."""
        hamiltonian = QubitOperator(
            pauli_strings=["XX", "ZZ"],
            coefficients=np.array([0.25, 0.5]),
        )
        builder = LCUBuilder(quantum_walk=True)
        container = builder.run(hamiltonian).get_container()
        lam = hamiltonian.schatten_norm

        # φ=0 → E=λ
        assert np.allclose(
            container.eigenvalue_from_phase(0.0),
            lam,
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )
        # φ=0.25 → E=0
        assert isinstance(container.eigenvalue_from_phase(0.25), float)
        assert np.isclose(container.eigenvalue_from_phase(0.25), 0.0, atol=float_comparison_absolute_tolerance)

    def test_walk_container_squared_folds_the_energy_sign(self):
        """Squaring the walk sends θ and π-θ to the same eigenphases, so both signs are reported."""
        container = LCUWalkContainer(_lcu_container(), power=2, scale=6.0)
        energy = 6.0 * np.cos(np.pi * 0.1)

        with pytest.raises(ValueError, match=r"ambiguous.*power 2"):
            container.eigenvalue_from_phase(0.1)
        assert np.allclose(
            container.eigenvalue_branches_from_phase(0.1),
            (-energy, energy),
            rtol=float_comparison_relative_tolerance,
            atol=float_comparison_absolute_tolerance,
        )

    @pytest.mark.parametrize(
        ("power", "phase_fraction", "expected_count"),
        [
            # Degeneracy is exact, not approximate: only phi = 0 and phi = 1/2 pair branches up.
            (4, 0.0, 3),
            (4, 0.5, 2),
            (4, 1.99e-12, 4),
            (9243, 0.5, 4622),
        ],
    )
    def test_walk_container_branch_count_is_exact(self, power, phase_fraction, expected_count):
        """A phase a hair away from a degeneracy keeps every branch distinct."""
        container = LCUWalkContainer(_lcu_container(), power=power, scale=6.0)

        branches = container.eigenvalue_branches_from_phase(phase_fraction)

        assert len(branches) == expected_count
        assert len(set(branches)) == expected_count

    @pytest.mark.parametrize("power", [1, 2, 3, 4])
    @pytest.mark.parametrize("energy", [-5.5, -1.25, 0.0, 3.0, 6.0])
    def test_walk_container_branches_are_sound_and_complete(self, power, energy):
        """Every branch re-encodes to the measured phase, and the true energy is among them."""
        lam = 6.0
        container = LCUWalkContainer(_lcu_container(), power=power, scale=lam)
        phase_fraction = (power * np.arccos(energy / lam) / (2 * np.pi)) % 1.0

        branches = np.array(container.eigenvalue_branches_from_phase(phase_fraction))

        assert len(branches) <= power
        assert np.all(np.diff(branches) > 0.0)
        # Soundness: pushing a branch back through W^p must reproduce the measured phase, up to
        # the conjugate eigenphase the walk cannot distinguish.
        walk_phase = power * np.arccos(np.clip(branches / lam, -1.0, 1.0)) / (2 * np.pi)
        offsets = np.stack([walk_phase - phase_fraction, walk_phase + phase_fraction]) % 1.0
        drift = np.minimum(offsets, 1.0 - offsets).min(axis=0)
        assert np.allclose(
            drift, 0.0, atol=float_comparison_absolute_tolerance, rtol=float_comparison_relative_tolerance
        )
        # Completeness: the energy the phase was built from is one of them.
        assert np.isclose(
            branches, energy, atol=float_comparison_absolute_tolerance, rtol=float_comparison_relative_tolerance
        ).any()

    def test_walk_container_powered_branches_survive_serialization(self):
        """Serialized walk containers keep the power that defines their inverse branches."""
        container = LCUWalkContainer(_lcu_container(), power=3, scale=6.0)

        restored = LCUWalkContainer.from_json(container.to_json())

        assert restored.power == 3
        assert restored.eigenvalue_branches_from_phase(0.1) == container.eigenvalue_branches_from_phase(0.1)
        with pytest.raises(ValueError, match="ambiguous"):
            restored.eigenvalue_from_phase(0.1)

    def test_walk_container_powered_scalar_inversion_when_branches_coincide(self):
        """A powered walk can still have a unique energy at a special phase."""
        container = LCUWalkContainer(_lcu_container(), power=2, scale=6.0)

        assert len(container.eigenvalue_branches_from_phase(0.5)) == 1
        assert container.eigenvalue_from_phase(0.5) == pytest.approx(0.0, abs=1e-12)

    def test_walk_container_rejects_a_non_positive_power(self):
        """A walk operator applied fewer than once represents nothing."""
        with pytest.raises(ValueError, match="power must be a positive integer"):
            LCUWalkContainer(_lcu_container(), power=0, scale=6.0)
