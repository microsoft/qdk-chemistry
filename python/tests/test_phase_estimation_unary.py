"""Tests for unary-iteration phase estimation with arbitrary query counts."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from collections import Counter
from itertools import pairwise

import numpy as np
import pytest
from qdk.test_utils import ArithmeticOpTester, dump_operation_on_state

from qdk_chemistry.algorithms.circuit_mapper.psp_mapper import PSPMapper
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.block_encoding.lcu import LCUBuilder
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution.trotter import Trotter
from qdk_chemistry.algorithms.phase_estimation.circuit_builder import unary_phase_estimation_builder
from qdk_chemistry.algorithms.phase_estimation.circuit_builder.unary_phase_estimation_builder import (
    QdkUnaryQpeCircuitBuilder,
    cosine_window_state,
)
from qdk_chemistry.algorithms.phase_estimation.unary_phase_estimation import (
    UnaryPhaseEstimation,
    _post_process_phase_estimation,
)
from qdk_chemistry.algorithms.state_preparation import identity_state_prep
from qdk_chemistry.algorithms.state_preparation.qrom_state_prep import QROMStatePreparation
from qdk_chemistry.data import (
    AlgorithmRef,
    Configuration,
    ModelOrbitals,
    QubitOperator,
    StateVectorContainer,
    Wavefunction,
)
from qdk_chemistry.data.circuit import Circuit, QsharpFactoryData
from qdk_chemistry.data.unitary_representation.base import UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.block_encoding import LCUContainer
from qdk_chemistry.data.unitary_representation.containers.quantum_walk import LCUWalkContainer
from qdk_chemistry.utils.qsharp import QSHARP_UTILS, get_qsharp_context, use_qsharp_context
from tests.helpers import native_trace, unary_qpe_window_distance
from tests.reference_tolerances import float_comparison_absolute_tolerance, float_comparison_relative_tolerance

try:
    import qdk.qre  # noqa: F401

    _HAS_QRE = True
except ImportError:
    _HAS_QRE = False


def _address_qubits(num_actions: int) -> int:
    """Number of address qubits the Q# operations expect for ``num_actions`` values."""
    return QSHARP_UTILS.UnaryIteration.AddressQubits(num_actions)


def _dumped_address_index(address_value: int, num_address_qubits: int) -> int:
    """Map a little-endian address value onto its index in the dumped statevector."""
    if num_address_qubits == 0:
        return 0
    return int(format(address_value, f"0{num_address_qubits}b")[::-1], 2)


def _decode(counts: dict[str, int], num_bits: int, *, resolve_positive_branch: bool = False):
    """Run the decoder against a walk whose block encoding has ``lambda = 1``."""
    return _post_process_phase_estimation(
        counts, num_bits, "qdk_unary", resolve_positive_branch, lambda phase: float(np.cos(2 * np.pi * phase))
    )


class TestUnaryIterationQsharp:
    """Statevector checks of the unary-iteration primitives against exact references."""

    @pytest.mark.parametrize("num_actions", [1, 2, 3, 5, 6, 7, 8, 9, 10, 13])
    def test_action_index_matches_every_address(self, qsharp_test_context, qsharp_test_utils, num_actions):
        """Classical routing must match the circuit, including unused address states."""
        tests = qsharp_test_utils.UnaryIterationTests
        num_address_qubits = _address_qubits(num_actions)
        tester = ArithmeticOpTester(
            tests.TestMakeFlagActionsOp(num_actions), [num_address_qubits, num_actions], context=qsharp_test_context
        )
        for address_value in range(1 << num_address_qubits):
            expected_index = tests.TestUnaryIterationActionIndex(num_actions, address_value)
            assert tester.run([address_value, 0]) == [address_value, 1 << expected_index], f"address {address_value}"

    @pytest.mark.parametrize("num_actions", [1, 2, 3, 5, 8])
    def test_one_hot_address_selects_exactly_one_action(self, qsharp_test_context, qsharp_test_utils, num_actions):
        """A basis-state address must fire the matching action and only that one."""
        num_address_qubits = _address_qubits(num_actions)
        for address_value in range(num_actions):
            op = qsharp_test_utils.UnaryIterationTests.TestMakeOneHotOp(num_actions, address_value)
            state = np.array(dump_operation_on_state(op, num_address_qubits + num_actions, context=qsharp_test_context))

            expected = np.zeros(1 << (num_address_qubits + num_actions), dtype=complex)
            expected[1 << (num_actions - 1 - address_value)] = 1.0
            np.testing.assert_allclose(state, expected, atol=1e-10, err_msg=f"address {address_value}")

    @pytest.mark.parametrize("num_actions", [2, 4, 8])
    def test_superposed_address_stays_coherent(self, qsharp_test_context, qsharp_test_utils, num_actions):
        """A superposed address must produce sum_a |a>|onehot(a)> with no ancilla residue."""
        num_address_qubits = _address_qubits(num_actions)
        op = qsharp_test_utils.UnaryIterationTests.TestMakeSuperposedAddressOp(num_actions)
        state = np.array(dump_operation_on_state(op, num_address_qubits + num_actions, context=qsharp_test_context))

        expected = np.zeros(1 << (num_address_qubits + num_actions), dtype=complex)
        for address_value in range(num_actions):
            index = _dumped_address_index(address_value, num_address_qubits) << num_actions
            expected[index | (1 << (num_actions - 1 - address_value))] = 1.0 / np.sqrt(num_actions)
        np.testing.assert_allclose(state, expected, atol=1e-10)

    @pytest.mark.parametrize(
        ("num_actions", "data"),
        [
            (2, [True, False]),
            (4, [True, False, False, True]),
            (7, [True, False, False, False, False, True, True]),
        ],
    )
    def test_exposed_control_is_an_equality_predicate(self, qsharp_test_context, qsharp_test_utils, num_actions, data):
        """Phasing the exposed control must imprint exactly the flagged sign pattern."""
        num_address_qubits = _address_qubits(num_actions)
        op = qsharp_test_utils.UnaryIterationTests.TestMakeControlPhasesOp(num_actions, data)
        state = np.array(dump_operation_on_state(op, num_address_qubits, context=qsharp_test_context))

        # Addresses at or above num_actions are outside the iteration's promise: the last
        # leaf fires on its control alone, so they alias onto a neighbouring action.
        amplitude = 1.0 / np.sqrt(1 << num_address_qubits)
        expected = np.array([-1.0 if flagged else 1.0 for flagged in data]) * amplitude
        actual = np.array([state[_dumped_address_index(a, num_address_qubits)] for a in range(num_actions)])
        np.testing.assert_allclose(actual, expected, atol=1e-10)


class TestBlockEncodingAgnosticSchedule:
    """The signed-power schedule must work for any self-inverse block encoding."""

    @pytest.mark.parametrize("num_queries", [1, 2, 3, 5, 7])
    def test_resource_optimization_preserves_logical_counts(self, qsharp_test_context, qsharp_test_utils, num_queries):
        """Repeating one representative slot must match the literal schedule's costs."""
        operation = qsharp_test_utils.UnaryPhaseEstimationTests.TestSignedPowerScheduleResources

        optimized = qsharp_test_context.logical_counts(operation, num_queries, True)
        direct = qsharp_test_context.logical_counts(operation, num_queries, False)

        assert optimized == direct

    @pytest.mark.parametrize("approximate_caching", [False, True])
    @pytest.mark.parametrize("compute_capacity", [4, 6])
    def test_placement_preserves_unary_tree_memory_traffic(
        self, qsharp_test_context, qsharp_test_utils, compute_capacity, approximate_caching
    ):
        """Placement must interleave the signed-power slots with the unary tree traversal."""
        operation = qsharp_test_utils.UnaryPhaseEstimationTests.TestSignedPowerScheduleMemoryTraffic
        actual = qsharp_test_context.logical_counts(operation, 100, compute_capacity, approximate_caching, True)
        direct = qsharp_test_context.logical_counts(operation, 100, compute_capacity, approximate_caching, False)

        assert direct["readFromMemoryCount"] > 0
        assert direct["writeToMemoryCount"] > 0
        assert actual == direct

    def test_uncached_native_trace_interleaves_queries_with_the_unary_tree(self, qsharp_uncached_test_context):
        """Without estimate caching, the all-compute trace walks the unary tree between consecutive queries."""
        ids = pytest.importorskip("qdk.qre.instruction_ids")
        queries = 6
        with use_qsharp_context(qsharp_uncached_test_context):
            trace = native_trace(_run_builder(QdkUnaryQpeCircuitBuilder(num_queries=queries))[0])

        # For (X + Z)/2 each SELECT touches the system with one CNOT and one CZ.
        system = queries.bit_length()
        index = system + 1
        gates = list(trace.flatten())
        starts = [i for i, g in enumerate(gates) if g.id == ids.CNOT and g.qubits == [index, system]]
        assert len(starts) == queries
        for start, end in pairwise(starts):
            assert any(g.id in (ids.CNOT, ids.CCX) and index not in g.qubits for g in gates[start + 1 : end])

    def test_cache_names_keep_block_encodings_of_one_width_apart(self, qsharp_test_context, qsharp_test_utils):
        """Under placement each cache name must replay its own block encoding."""
        operation = qsharp_test_utils.UnaryPhaseEstimationTests.TestBlockEncodingsOfOneWidth
        placed = qsharp_test_context.logical_counts(operation, 5, 4)
        unplaced = qsharp_test_context.logical_counts(operation, 5, -1)

        assert placed["tCount"] == unplaced["tCount"]

    def test_replay_of_a_measuring_block_encoding_is_opt_in(self, qsharp_test_context, qsharp_test_utils):
        """Only approximate caching replays a block encoding that measures more than one qubit."""
        operation = qsharp_test_utils.UnaryPhaseEstimationTests.TestMeasuringBlockEncoding
        exact = qsharp_test_context.logical_counts(operation, 5, 4, False)
        approximate = qsharp_test_context.logical_counts(operation, 5, 4, True)

        assert "approximateReplayCount" not in exact
        assert approximate["approximateReplayCount"] == 4
        assert approximate["tCount"] == exact["tCount"]

    def test_disabled_estimate_caching_overrides_approximate_replay(self, qsharp_uncached_test_context):
        """A context without estimate caching executes the block encoding in every query."""
        test_utils = qsharp_uncached_test_context.code.QDKChemistry.TestUtils
        operation = test_utils.UnaryPhaseEstimationTests.TestMeasuringBlockEncoding
        exact = qsharp_uncached_test_context.logical_counts(operation, 5, 4, False)
        approximate = qsharp_uncached_test_context.logical_counts(operation, 5, 4, True)

        assert approximate == exact

    @pytest.mark.parametrize(
        ("num_queries", "address_value"),
        [(p, t) for p in (1, 2, 3, 5) for t in range(p + 1)],
    )
    def test_psp_schedule_matches_the_explicit_walk_power(
        self, qsharp_test_context, qsharp_test_utils, num_queries, address_value
    ):
        """A PREPARE-SELECT-PREPARE walk must obey the same ``W^(p - 2t)`` contract."""
        psp = qsharp_test_context.code.QDKChemistry.Utils.PrepSelPrep
        op = qsharp_test_utils.UnaryPhaseEstimationTests.TestMakeSignedPowerScheduleAgainstWalkOp(
            qsharp_test_utils.PrepSelPrepTests.TestMakeBlockEncodingOp(0.7),
            psp.MakeAncillaReflectionOp(1, 1),
            num_queries,
            address_value,
            0.9,
        )
        num_address_qubits = _address_qubits(num_queries + 1)
        state = np.array(dump_operation_on_state(op, num_address_qubits + 2, context=qsharp_test_context))

        expected = np.zeros(1 << (num_address_qubits + 2), dtype=complex)
        expected[0] = np.cos(0.45)  # system |0>, ancilla |0>
        expected[2] = np.sin(0.45)  # system |1>, ancilla |0>
        np.testing.assert_allclose(state, expected, atol=1e-10)

    @pytest.mark.parametrize("theta", [0.35, 1.3, np.pi / 2])
    def test_psp_schedule_holds_for_every_encoded_eigenvalue(self, qsharp_test_context, qsharp_test_utils, theta):
        """The contract must not depend on what the block encoding encodes."""
        psp = qsharp_test_context.code.QDKChemistry.Utils.PrepSelPrep
        op = qsharp_test_utils.UnaryPhaseEstimationTests.TestMakeSignedPowerScheduleAgainstWalkOp(
            qsharp_test_utils.PrepSelPrepTests.TestMakeBlockEncodingOp(theta),
            psp.MakeAncillaReflectionOp(1, 1),
            3,
            1,
            0.9,
        )
        state = np.array(dump_operation_on_state(op, 4, context=qsharp_test_context))

        expected = np.zeros(1 << 4, dtype=complex)
        expected[0] = np.cos(0.45)
        expected[2] = np.sin(0.45)
        np.testing.assert_allclose(state, expected, atol=1e-10)


class TestPhaseWindowState:
    """Window states prepared on the phase register."""

    @pytest.mark.parametrize("num_queries", [1, 2, 4, 9, 15, 24, 25])
    def test_cosine_window_symmetry_and_padding(self, num_queries):
        """The normalized active window is exactly symmetric before zero padding."""
        window = np.array(cosine_window_state(num_queries))
        n = num_queries + 1
        assert window.size == 1 << num_queries.bit_length()
        np.testing.assert_array_equal(window[:n], window[:n][::-1])
        np.testing.assert_array_equal(window[n:], 0.0)
        expected = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
        np.testing.assert_allclose(window[:n], expected, rtol=0, atol=1e-15)

    @pytest.mark.parametrize("num_queries", [4, 9, 24, 25])
    def test_cosine_is_single_lobed(self, num_queries):
        """The cosine window peaks in the middle and decays monotonically to both edges."""
        amplitudes = np.array(cosine_window_state(num_queries))[: num_queries + 1]

        maxima = np.flatnonzero(np.isclose(amplitudes, amplitudes.max(), rtol=0.0, atol=1e-15))
        first, last = int(maxima[0]), int(maxima[-1])

        assert 0 < first <= last < len(amplitudes) - 1, "the lobe must be interior"
        assert last - first <= 1, f"a single lobe peaks over at most two slots, got {last - first + 1}"
        assert np.all(np.diff(amplitudes[: first + 1]) > 0.0)
        assert np.all(np.diff(amplitudes[last:]) < 0.0)

    def test_cosine_suppresses_spectral_leakage_relative_to_uniform(self):
        """The cosine window's phase spectrum has far lighter tails than a uniform one."""
        num_queries, oversampling = 31, 32
        windows = {
            "cosine": np.array(cosine_window_state(num_queries))[: num_queries + 1],
            "uniform": np.ones(num_queries + 1) / np.sqrt(num_queries + 1),
        }

        def tail_probability(window: str, bins: int) -> float:
            amplitudes = windows[window]
            spectrum = np.abs(np.fft.fft(amplitudes, amplitudes.size * oversampling)) ** 2
            spectrum /= spectrum.sum()
            offsets = np.arange(spectrum.size) - int(np.argmax(spectrum))
            distance = np.minimum(offsets % spectrum.size, (-offsets) % spectrum.size)
            return float(spectrum[distance > bins * oversampling].sum())

        assert tail_probability("cosine", 2) < 0.1 * tail_probability("uniform", 2)
        assert tail_probability("cosine", 4) < 1e-3


class TestPhaseDecoding:
    """Decoding of the doubled measured phase."""

    @pytest.mark.parametrize("resolve_positive_branch", [True, False])
    def test_dominant_phase_merges_conjugate_counts(self, resolve_positive_branch):
        """Conjugate bins are summed before the winner is selected."""
        counts = {"010": 3, "110": 3, "001": 5}  # 2/8 and 6/8 are conjugates, 1/8 is a separate bin
        result = _decode(counts, 3, resolve_positive_branch=resolve_positive_branch)
        expected = 0.125 if resolve_positive_branch else 0.375
        assert result.canonical_phase_fraction == pytest.approx(expected)
        # The reported bin and its fraction name the folded phase, so both branches agree.
        assert result.bitstring_msb_first == "010"
        assert result.phase_fraction == pytest.approx(0.25)
        assert result.bitstring_counts == counts

    @pytest.mark.parametrize("num_bits", [1, 2, 3, 4])
    def test_the_two_sign_branches_partition_the_spectrum(self, num_bits):
        """The flag picks a branch of a sign ambiguity; it must not change the magnitude."""
        for value in range(1 << num_bits):
            counts = {format(value, f"0{num_bits}b"): 1}
            positive = _decode(counts, num_bits, resolve_positive_branch=True)
            negative = _decode(counts, num_bits, resolve_positive_branch=False)
            assert 0.0 <= positive.canonical_phase_fraction <= 0.25
            assert positive.canonical_phase_fraction + negative.canonical_phase_fraction == pytest.approx(0.5)
            assert positive.raw_energy == pytest.approx(-negative.raw_energy)
            # The flag names which of the two branches is resolved, not which magnitude is reported.
            assert np.isclose(
                positive.resolved_energy,
                positive.raw_energy,
                rtol=float_comparison_relative_tolerance,
                atol=float_comparison_absolute_tolerance,
            )
            assert np.isclose(
                negative.resolved_energy,
                negative.raw_energy,
                rtol=float_comparison_relative_tolerance,
                atol=float_comparison_absolute_tolerance,
            )
            assert np.greater_equal(positive.raw_energy, -float_comparison_absolute_tolerance)
            assert np.less_equal(negative.raw_energy, float_comparison_absolute_tolerance)

    def test_branching_is_still_two_candidates_at_the_degenerate_phase(self):
        """The half-way bin is the one that collapses, so pin it directly."""
        result = _decode({"10": 1}, 2, resolve_positive_branch=True)
        assert result.canonical_phase_fraction == pytest.approx(0.25)
        assert result.branching == pytest.approx((0.0, 0.0), abs=1e-12)

    @pytest.mark.parametrize("resolve_positive_branch", [True, False])
    def test_tied_counts_decode_independently_of_shot_order(self, resolve_positive_branch):
        """Bins that tie on counts must not decode differently just because they arrived in a different order."""
        tied = {"001": 4, "011": 4}
        forward = _decode(tied, 3, resolve_positive_branch=resolve_positive_branch)
        reversed_order = _decode(dict(reversed(tied.items())), 3, resolve_positive_branch=resolve_positive_branch)

        assert forward.canonical_phase_fraction == pytest.approx(reversed_order.canonical_phase_fraction)
        assert forward.bitstring_msb_first == reversed_order.bitstring_msb_first
        # The tie is broken toward the smaller phase fraction of the two candidates.
        expected = 0.0625 if resolve_positive_branch else 0.3125
        assert forward.canonical_phase_fraction == pytest.approx(expected)


class _Stub:
    """A nested-algorithm stand-in whose ``run`` hands back a fixed object."""

    def __init__(self, result) -> None:
        self._result = result

    def run(self, *_args, **_kwargs):
        """Return the fixed result."""
        return self._result


def _hamiltonian() -> QubitOperator:
    """``H = (X + Z)/2`` on a single qubit."""
    return QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.5, 0.5]))


def _make_builder(num_queries: int = 3, **nested) -> QdkUnaryQpeCircuitBuilder:
    """Build the unary builder with the ``nested`` algorithms substituted by setting name."""
    builder = QdkUnaryQpeCircuitBuilder(num_queries=num_queries)
    original = builder._create_nested
    builder._create_nested = lambda name, *a, **kw: nested[name] if name in nested else original(name, *a, **kw)
    return builder


def _run_builder(builder: QdkUnaryQpeCircuitBuilder, state_preparation: Circuit | None = None):
    """Run ``builder`` against ``H = (X + Z)/2``."""
    hamiltonian = _hamiltonian()
    return builder.run(
        state_preparation=state_preparation or identity_state_prep(hamiltonian.num_qubits),
        qubit_hamiltonian=hamiltonian,
    )


class TestMisconfigurationIsSurfaced:
    """Rejected configurations must raise, and overridden settings must warn."""

    @pytest.mark.parametrize("num_queries", [0, -1, -7])
    def test_a_non_positive_query_count_is_rejected(self, num_queries):
        """``num_queries`` sizes the whole schedule, so it must be positive."""
        with pytest.raises(ValueError, match="num_queries must be a positive integer"):
            QdkUnaryQpeCircuitBuilder(num_queries=num_queries).resolve_num_queries()

    @pytest.mark.parametrize("compute_capacity", [0, -2])
    def test_an_invalid_compute_capacity_is_rejected(self, compute_capacity):
        """Memory placement accepts a positive compute capacity or the disabled sentinel."""
        with pytest.raises(ValueError, match="compute_capacity must be -1 or a positive integer"):
            _run_builder(QdkUnaryQpeCircuitBuilder(num_queries=3, compute_capacity=compute_capacity))

    def test_time_evolution_is_rejected(self):
        """Unary QPE rejects a Trotter step, which is not self-inverse."""
        with pytest.raises(ValueError, match="Requires an LCU or SOSSA block encoding"):
            _run_builder(_make_builder(unitary_builder=Trotter(time=0.1, num_divisions=1)))

    @pytest.mark.parametrize(
        ("declared_width", "message"),
        [(None, "did not report num_qubits"), (1, "non-empty ancilla register"), (0, "non-empty ancilla register")],
    )
    def test_a_mapper_that_leaves_nothing_to_reflect_about_is_rejected(self, declared_width, message):
        """The builder reflects the ancilla tail that ``Circuit.num_qubits`` implies."""
        mapper = _Stub(Circuit(qasm="OPENQASM 3.0;\n", num_qubits=declared_width))
        with pytest.raises(ValueError, match=message):
            _run_builder(_make_builder(circuit_mapper=mapper))

    def test_a_state_preparation_without_a_qsharp_operation_is_rejected(self):
        """The schedule threads the state prep into a Q# operation, so QASM alone is not enough."""
        with pytest.raises(RuntimeError, match="State preparation has no Q# operation"):
            _run_builder(_make_builder(), state_preparation=Circuit(qasm="OPENQASM 3.0;\n"))

    def test_a_state_preparation_wider_than_the_register_it_gets_is_rejected(self):
        """A PREPARE oracle keeps ancilla past its index, so it cannot stand in as an initial state."""
        wide = Circuit(qasm="OPENQASM 3.0;\n", qsharp_op=QSHARP_UTILS.PrepSelPrep.NoOpPrepare, num_qubits=3)
        with pytest.raises(ValueError, match="acts on 3 qubits"):
            _run_builder(_make_builder(), state_preparation=wide)

    @pytest.mark.parametrize(
        ("setting", "algorithm", "message"),
        [
            ("qpe_circuit_builder", "qdk_standard", "QdkUnaryQpeCircuitBuilder"),
            ("circuit_executor", "qdk_full_state_simulator", "qdk_sparse_state_simulator"),
        ],
    )
    def test_an_unsupported_nested_algorithm_is_rejected(self, setting, algorithm, message):
        """The doubled phase needs the unary builder, and the recursive Q# needs the sparse simulator."""
        qpe = UnaryPhaseEstimation(shots=8)
        qpe.settings().set(setting, AlgorithmRef(setting, algorithm))
        hamiltonian = _hamiltonian()
        with pytest.raises(TypeError, match=message):
            qpe.run(
                qubit_hamiltonian=hamiltonian,
                state_preparation=identity_state_prep(hamiltonian.num_qubits),
            )

    def test_a_configured_num_bits_is_ignored_with_a_warning(self, monkeypatch):
        """The query count fixes the register size, so ``num_bits`` cannot also set it."""
        warnings: list[str] = []
        monkeypatch.setattr(unary_phase_estimation_builder.Logger, "warn", warnings.append)
        builder = _make_builder()
        builder.settings().set("num_bits", 7)

        _run_builder(builder)

        assert any("num_bits=7 is ignored" in message for message in warnings), warnings

    @pytest.mark.parametrize("quantum_walk", [True, False])
    def test_a_carried_power_is_ignored_with_a_warning(self, monkeypatch, quantum_walk):
        """The schedule picks its own power per slot, so a container power is meaningless."""
        warnings: list[str] = []
        monkeypatch.setattr(unary_phase_estimation_builder.Logger, "warn", warnings.append)
        container = LCUBuilder(quantum_walk=True).run(_hamiltonian()).get_container()
        powered = UnitaryRepresentation(
            container=LCUWalkContainer(container.block_encoding, power=2, scale=container.scale)
            if quantum_walk
            else LCUContainer(container.block_encoding.prepare, container.block_encoding.select, power=2)
        )

        _run_builder(_make_builder(unitary_builder=_Stub(powered)))

        assert any("power 2 is ignored" in message for message in warnings), warnings


class TestRegisterSizeHasOneDefinition:
    """The phase register width must have a single definition across Python and Q#."""

    @pytest.mark.parametrize("num_queries", [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 63, 64])
    def test_python_and_qsharp_agree_on_the_phase_register_size(self, num_queries):
        """``resolve_num_queries``, ``PhaseRegisterSize`` and ``AddressQubits`` are one quantity.

        They agreed by coincidence of three separate formulas before; ``PhaseRegisterSize``
        now delegates to ``AddressQubits``, and this pins the Python side to the same value.
        """
        resolved, num_bits = QdkUnaryQpeCircuitBuilder(num_queries=num_queries).resolve_num_queries()
        assert resolved == num_queries, "the configured query count is applied as given"

        context = get_qsharp_context()
        qsharp_phase_bits = context.eval(f"QDKChemistry.Utils.UnaryPhaseEstimation.PhaseRegisterSize({resolved})")
        qsharp_address_bits = context.eval(f"QDKChemistry.Utils.UnaryIteration.AddressQubits({resolved + 1})")

        assert num_bits == qsharp_phase_bits == qsharp_address_bits
        assert (1 << num_bits) >= resolved + 1
        assert (1 << (num_bits - 1)) < resolved + 1, "the register must be the narrowest that addresses its slots"

    @pytest.mark.parametrize("num_actions", [1, 2, 3, 4, 5, 8, 9, 16, 17, 1024, 1025, 2**20, 2**29, 2**31])
    def test_address_width_is_exact_at_large_powers_of_two(self, num_actions):
        """``AddressQubits`` must be integer-exact where ``Ceiling(Lg(...))`` is not.

        The floating-point form returns 32 for ``2**31``, over-allocating the address
        register and tripping the power-of-two facts that guard the recursion. ``2**29``
        is the smallest power of two it gets wrong, so it is the case a realistic input
        could plausibly reach.
        """
        context = get_qsharp_context()
        computed = context.eval(f"QDKChemistry.Utils.UnaryIteration.AddressQubits({num_actions})")

        assert computed == (num_actions - 1).bit_length()
        assert (1 << computed) >= num_actions


class TestUnaryQpeEndToEnd:
    """End-to-end checks of ``MakeUnaryQPECircuit`` on a walk with an exact eigenphase."""

    @staticmethod
    def _measure(test_utils, num_queries: int, k: int, system_angle: float) -> int:
        """Run the synthetic-walk QPE with a uniform window from ``Ry(system_angle)|0>`` and decode the register."""
        num_states = num_queries + 1
        assert num_states & (num_states - 1) == 0, "a uniform window reads an exact bin only on a full register"
        theta = -np.pi * k / num_states
        window = [num_states**-0.5] * num_states
        results = test_utils.UnaryPhaseEstimationTests.TestRunSyntheticWalkQpe(num_queries, theta, system_angle, window)
        return int("".join("1" if str(bit) == "One" else "0" for bit in reversed(results)), 2)

    @pytest.mark.parametrize(
        ("num_queries", "k", "system_state"),
        [(m, k, s) for m in (3, 7) for k in range(m + 1) for s in (0, 1)],
    )
    def test_measured_bin_is_twice_the_walk_phase(self, qsharp_test_utils, num_queries, k, system_state):
        """The measured register must read exactly ``2*phi*N``."""
        num_states = num_queries + 1
        expected = (-k) % num_states if system_state == 1 else k
        assert self._measure(qsharp_test_utils, num_queries, k, system_state * np.pi) == expected

    @pytest.mark.parametrize("system_angle", [np.pi / 2, 2 * np.pi / 3])
    def test_superposed_input_splits_across_both_eigenphase_bins(self, qsharp_test_utils, system_angle):
        """A non-eigenstate must land in the two eigenphase bins with the overlap weights."""
        num_queries, k, shots = 7, 3, 256
        num_states = num_queries + 1
        ground_bin, excited_bin = k, (-k) % num_states

        measured = np.array([self._measure(qsharp_test_utils, num_queries, k, system_angle) for _ in range(shots)])

        assert set(np.unique(measured).tolist()) == {ground_bin, excited_bin}
        assert np.mean(measured == excited_bin) == pytest.approx(np.sin(system_angle / 2) ** 2, abs=0.12)

    @pytest.mark.parametrize("resolve_positive_branch", [True, False])
    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_decoder_recovers_the_walk_phase(self, qsharp_test_utils, k, resolve_positive_branch):
        """The measured bin, run through the decoder, returns the walk phase.

        The two eigenvectors carry conjugate phases ``+-phi`` and land in
        conjugate bins, which the decoder must fold onto the same answer. The sign flag
        only chooses which of the two mirror branches that answer is reported on.
        """
        num_queries = 7
        num_states = num_queries + 1
        num_bits = num_queries.bit_length()

        walk_phase = k / (2 * num_states)
        expected_phase = walk_phase if resolve_positive_branch else 0.5 - walk_phase
        for system_state in (0, 1):
            measured_bin = self._measure(qsharp_test_utils, num_queries, k, system_state * np.pi)
            counts = {format(measured_bin, f"0{num_bits}b"): 1}
            result = _decode(counts, num_bits, resolve_positive_branch=resolve_positive_branch)
            assert result.canonical_phase_fraction == pytest.approx(expected_phase)

    @pytest.mark.parametrize(
        ("num_queries", "doubled_phase"), [(5, 0.3), (7, 0.3), (8, 0.07), (20, 9 / 16), (31, 0.37)]
    )
    def test_cosine_window_sets_the_bin_distribution(
        self, qsharp_test_context, qsharp_test_utils, num_queries, doubled_phase
    ):
        """A cosine window indexed by schedule slot reads out its predicted bins on padded and full registers."""
        rows = qsharp_test_context.run(
            qsharp_test_utils.UnaryPhaseEstimationTests.TestRunSyntheticWalkQpe,
            2000,
            num_queries,
            -np.pi * doubled_phase,
            0.0,
            cosine_window_state(num_queries),
            seed=11,
        )
        counts = Counter("".join("1" if str(bit) == "One" else "0" for bit in reversed(row)) for row in rows)
        assert unary_qpe_window_distance(dict(counts), num_queries, doubled_phase) < 0.05

    @pytest.mark.parametrize("num_queries", [6, 8, 11, 23, 63])
    def test_builder_defaults_recover_the_ground_state_energy(self, num_queries):
        r"""The shipped builder defaults recover :math:`H = (X + Z)/2` with the cosine window's bin distribution."""
        num_bits = num_queries.bit_length()
        assert (num_queries + 1 < 1 << num_bits) == (num_queries != 63), "sweep must mix padded and exact registers"

        hamiltonian = QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.5, 0.5]))
        energies, vectors = np.linalg.eigh(hamiltonian.to_matrix())
        state_prep_params = {
            "rowMap": list(range(hamiltonian.num_qubits - 1, -1, -1)),
            "stateVector": np.real(vectors[:, 0]).tolist(),
            "expansionOps": [],
            "numQubits": hamiltonian.num_qubits,
        }
        state_preparation = Circuit(
            qsharp_factory=QsharpFactoryData(
                program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit,
                parameter=state_prep_params,
            ),
            qsharp_op=QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params),
        )

        qpe = UnaryPhaseEstimation(shots=1000)
        qpe.settings().set(
            "qpe_circuit_builder", AlgorithmRef("qpe_circuit_builder", "qdk_unary", num_queries=num_queries)
        )
        qpe.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator"))
        result = qpe.run(qubit_hamiltonian=hamiltonian, state_preparation=state_preparation)

        assert result.raw_energy == pytest.approx(float(energies[0]), abs=1e-9)
        doubled_phase = float(np.arccos(energies[0]) / np.pi)
        assert unary_qpe_window_distance(result.bitstring_counts, num_queries, doubled_phase) < 0.06

    @pytest.mark.parametrize(
        "prepare",
        [
            AlgorithmRef("state_prep", "alias_sampling", bits_precision=2),
            AlgorithmRef("state_prep", "qrom", rotation_bit_precision=5),
        ],
        ids=["alias_sampling", "qrom"],
    )
    def test_lcu_prepare_recovers_the_ground_state_energy(self, prepare: AlgorithmRef):
        """Unary QPE returns the ground-state energy with alias or QROM PREPARE in the LCU walk.

        QROM rotates through the phase gradient the QPE circuit prepares once.
        """
        num_queries = 7
        # Multiples of 1/16 keep the alias table exact, and this ground energy lands on a
        # phase bin. Retuning them can push it between bins, where the error exceeds the bound.
        hamiltonian = QubitOperator(pauli_strings=["XX", "ZZ", "XZ"], coefficients=np.array([0.1875, 0.25, 0.5625]))
        energies, vectors = np.linalg.eigh(hamiltonian.to_matrix())
        state_prep_params = {
            "rowMap": list(range(hamiltonian.num_qubits - 1, -1, -1)),
            "stateVector": np.real(vectors[:, 0]).tolist(),
            "expansionOps": [],
            "numQubits": hamiltonian.num_qubits,
        }
        state_preparation = Circuit(
            qsharp_factory=QsharpFactoryData(
                program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit,
                parameter=state_prep_params,
            ),
            qsharp_op=QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params),
        )

        qpe = UnaryPhaseEstimation(shots=200)
        qpe.settings().set(
            "qpe_circuit_builder",
            AlgorithmRef(
                "qpe_circuit_builder",
                "qdk_unary",
                num_queries=num_queries,
                circuit_mapper=AlgorithmRef(
                    "circuit_mapper",
                    "prepare_select_prepare",
                    prepare=prepare,
                ),
            ),
        )
        qpe.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator"))

        result = qpe.run(qubit_hamiltonian=hamiltonian, state_preparation=state_preparation)

        assert result.raw_energy == pytest.approx(float(energies[0]), abs=0.02)

    def test_a_plain_lcu_block_encoding_recovers_the_ground_state_energy(self):
        """Unary QPE recovers the energy from an LCU built without ``quantum_walk``."""
        # lambda = 1.5 puts the phase on a bin; a decode without lambda would miss.
        hamiltonian = QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.75, 0.75]))
        energies, vectors = np.linalg.eigh(hamiltonian.to_matrix())
        state_prep_params = {
            "rowMap": list(range(hamiltonian.num_qubits - 1, -1, -1)),
            "stateVector": np.real(vectors[:, 0]).tolist(),
            "expansionOps": [],
            "numQubits": hamiltonian.num_qubits,
        }
        state_preparation = Circuit(
            qsharp_factory=QsharpFactoryData(
                program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit,
                parameter=state_prep_params,
            ),
            qsharp_op=QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params),
        )

        qpe = UnaryPhaseEstimation(shots=200)
        qpe.settings().set(
            "qpe_circuit_builder",
            AlgorithmRef(
                "qpe_circuit_builder",
                "qdk_unary",
                num_queries=7,
                unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "lcu", quantum_walk=False),
            ),
        )
        qpe.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator"))

        result = qpe.run(qubit_hamiltonian=hamiltonian, state_preparation=state_preparation)

        assert result.raw_energy == pytest.approx(float(energies[0]), abs=1e-9)


def test_the_builder_reflects_the_ancilla_tail_the_mapper_declared():
    """Every qubit the mapper exposes past the system register is reflected about."""
    hamiltonian = QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.5, 0.5]))
    rep = LCUBuilder(quantum_walk=True).run(hamiltonian)
    declared = PSPMapper().run(rep).num_qubits
    assert declared is not None

    builder = QdkUnaryQpeCircuitBuilder(num_queries=3)
    circuit = builder.run(
        state_preparation=identity_state_prep(hamiltonian.num_qubits),
        qubit_hamiltonian=hamiltonian,
    )[0]

    assert circuit._qsharp_factory.parameter["numAncillas"] == declared - hamiltonian.num_qubits


@pytest.mark.parametrize(
    ("compute_capacity", "cached", "warns"), [(-1, True, False), (2, True, True), (2, False, False)]
)
def test_the_builder_passes_compute_capacity_to_qsharp(
    compute_capacity, cached, warns, *, qsharp_test_context, qsharp_uncached_test_context, monkeypatch
):
    """Forward the capacity unchanged and warn only when placement can reuse cached costs."""
    warnings: list[str] = []
    monkeypatch.setattr(unary_phase_estimation_builder.Logger, "warn", warnings.append)
    with use_qsharp_context(qsharp_test_context if cached else qsharp_uncached_test_context):
        circuit = _run_builder(QdkUnaryQpeCircuitBuilder(num_queries=3, compute_capacity=compute_capacity))[0]

    assert circuit._qsharp_factory.parameter["computeCapacity"] == compute_capacity
    assert any("estimate_caching=False" in message for message in warnings) is warns


@pytest.mark.parametrize(("compute_capacity", "approximate_estimate_caching"), [(-1, False), (2, False), (2, True)])
def test_the_circuit_lowers_to_qir(compute_capacity, approximate_estimate_caching):
    """The circuit must lower to QIR whether or not memory placement and estimate caching are requested."""
    builder = QdkUnaryQpeCircuitBuilder(
        num_queries=3, compute_capacity=compute_capacity, approximate_estimate_caching=approximate_estimate_caching
    )
    circuit = _run_builder(builder)[0]

    assert "__quantum__qis__" in str(circuit.get_qir())


def test_the_estimate_cache_name_identifies_the_block_encoding_but_not_the_schedule():
    """Distinct block encodings get distinct resource-estimation cache names; the query schedule keeps the name."""

    def cache_name(hamiltonian=None, **settings):
        hamiltonian = hamiltonian or _hamiltonian()
        circuit = QdkUnaryQpeCircuitBuilder(**{"num_queries": 3, **settings}).run(
            state_preparation=identity_state_prep(hamiltonian.num_qubits),
            qubit_hamiltonian=hamiltonian,
        )[0]
        return circuit._qsharp_factory.parameter["cacheName"]

    reference = cache_name()
    assert cache_name(num_queries=5, compute_capacity=2) == reference
    assert cache_name(QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.25, 0.75]))) != reference
    multi_controlled = AlgorithmRef("circuit_mapper", "prepare_select_prepare", select_method="multi_controlled")
    assert cache_name(circuit_mapper=multi_controlled) != reference


@pytest.mark.skipif(not _HAS_QRE, reason="qdk.qre not available")
def test_a_positive_compute_capacity_moves_qubits_into_memory():
    """A honoured ``computeCapacity`` splits the estimate into a compute and a memory area.

    ``Circuit.estimate`` reports one ``numQubits`` total and cannot see the split, so an
    ignored capacity looks identical to an honoured one. Only a memory-aware ISA, which
    yokes a memory code onto the compute code, supplies the ``MEMORY`` instruction the
    capacity-bounded trace requires.
    """
    from qdk.qre import PSSPC, LatticeSurgery, estimate  # noqa: PLC0415
    from qdk.qre.models import (  # noqa: PLC0415
        GateBased,
        RoundBasedFactory,
        SurfaceCode,
        TwoDimensionalYokedSurfaceCode,
    )
    from qdk.qre.property_keys import LOGICAL_COMPUTE_QUBITS, LOGICAL_MEMORY_QUBITS  # noqa: PLC0415

    distances = list(range(5, 26, 2))
    isa_query = (
        SurfaceCode.q(distance=distances)
        * RoundBasedFactory.q(use_cache=True, code_query=SurfaceCode.q(distance=distances))
        * TwoDimensionalYokedSurfaceCode.q(source=SurfaceCode.q(distance=distances))
    )
    trace_query = PSSPC.q() * LatticeSurgery.q()
    architecture = GateBased(error_rate=1e-4, gate_time=50, measurement_time=100)

    def split(compute_capacity: int) -> tuple[int, int]:
        circuit = _run_builder(QdkUnaryQpeCircuitBuilder(num_queries=3, compute_capacity=compute_capacity))[0]
        result = estimate(circuit.get_qre_application(), architecture, isa_query, trace_query, max_error=0.1)
        entries = list(result)
        assert entries, f"capacity {compute_capacity} admitted no feasible estimate"
        best = min(entries, key=lambda entry: entry.qubits)
        return best.properties.get(LOGICAL_COMPUTE_QUBITS, 0), best.properties.get(LOGICAL_MEMORY_QUBITS, 0)

    disabled_compute, disabled_memory = split(-1)
    capacities = (1, 2, 4)
    capped = {capacity: split(capacity) for capacity in capacities}

    assert disabled_memory == 0, f"the disabled sentinel reserved {disabled_memory} memory qubits"
    for capacity, (compute, memory) in capped.items():
        assert memory > 0, f"capacity {capacity} left every qubit in compute ({compute}, {memory})"
        assert compute < disabled_compute, (
            f"capacity {capacity} did not shrink the compute area: {compute} against {disabled_compute} when disabled"
        )

    computes = [capped[capacity][0] for capacity in capacities]
    assert computes == sorted(computes), f"the compute area is not monotone in the capacity: {capped}"
    assert len(set(computes)) > 1, f"every capacity produced the same compute area, so it is ignored: {capped}"


def _ground_state_wavefunction(hamiltonian: QubitOperator) -> Wavefunction:
    """Wrap a Hamiltonian's ground eigenvector as a single-qubit Wavefunction."""
    _, vectors = np.linalg.eigh(hamiltonian.to_matrix())
    amplitudes = np.real(vectors[:, 0])
    dets = [Configuration.from_bitstring(format(idx, "01b")[::-1]) for idx in range(len(amplitudes))]
    return Wavefunction(StateVectorContainer(amplitudes, dets, ModelOrbitals(1)))


def test_qrom_initial_state_prep_recovers_the_ground_state_energy():
    """QROM rotates through the shared gradient, so QPE must prepare it before the state prep."""
    hamiltonian = QubitOperator(pauli_strings=["X", "Z"], coefficients=np.array([0.5, 0.5]))
    energies, _ = np.linalg.eigh(hamiltonian.to_matrix())
    state_preparation = QROMStatePreparation(rotation_bit_precision=8, allocate_phase_gradient=False).run(
        _ground_state_wavefunction(hamiltonian)
    )

    qpe = UnaryPhaseEstimation(shots=200)
    qpe.settings().set("qpe_circuit_builder", AlgorithmRef("qpe_circuit_builder", "qdk_unary", num_queries=6))
    qpe.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator"))

    result = qpe.run(qubit_hamiltonian=hamiltonian, state_preparation=state_preparation)

    assert result.raw_energy == pytest.approx(float(energies[0]), abs=0.02)
