"""Tests for the unitary synthesis circuit mappers and their Q# building blocks."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import numpy as np
import pytest
from qdk.test_utils import dump_operation_on_state
from scipy import sparse
from scipy.stats import ortho_group

from qdk_chemistry._core.utils.unitary_synthesis import block_sparse_isometry_synthesis
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import Circuit, UnitaryMatrixContainer, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)
from qdk_chemistry.utils.qsharp import get_qsharp_context, use_qsharp_context

from .helpers import apply_operation, assert_states_match_up_to_global_phase

_DENSE, _BLOCK_SPARSE = "unitary_synthesis_dense", "unitary_synthesis_block_sparse"
# Ry rounds to a grid of 4*pi/2^b radians, so each angle is off by at most 2*pi/2^b modulo 4*pi.
# This infidelity threshold is for the small circuits below, not a per-angle error bound.
_INFIDELITY_TOLERANCE = 1e-3


def _bit_reversal(num_qubits: int) -> np.ndarray:
    """Return the permutation that maps little-endian basis indices to dump (big-endian) indices."""
    indices = np.arange(1 << num_qubits)
    reversed_indices = np.zeros_like(indices)
    for bit in range(num_qubits):
        reversed_indices |= ((indices >> bit) & 1) << (num_qubits - 1 - bit)
    return reversed_indices


def _representation(matrix) -> UnitaryRepresentation:
    """Wrap a matrix in a unitary representation."""
    return UnitaryRepresentation(UnitaryMatrixContainer(matrix))


def _block_sparse(block_sizes: list[int], seed: int) -> sparse.csc_array:
    """Return a row- and column-permuted block-diagonal orthogonal matrix."""
    rng = np.random.default_rng(seed)
    blocks = [
        sparse.coo_array(ortho_group.rvs(size, random_state=rng) if size > 1 else [[-1.0]]) for size in block_sizes
    ]
    matrix = sparse.block_diag(blocks, format="csc")
    dimension = matrix.shape[0]
    return sparse.csc_array(matrix[rng.permutation(dimension)][:, rng.permutation(dimension)])


def _assert_realizes(circuit, matrix, seed: int, preimage=None) -> None:
    """Assert that ``circuit`` maps ``preimage @ a`` to ``matrix @ a`` up to a global phase for a random unit ``a``."""
    num_qubits = matrix.shape[0].bit_length() - 1
    coefficients = np.random.default_rng(seed).normal(size=matrix.shape[1])
    coefficients /= np.linalg.norm(coefficients)
    circuit_input = coefficients if preimage is None else preimage @ coefficients
    op = circuit._qsharp_op
    num_ancillas = circuit.metadata.num_phase_gradient_ancillas
    if num_ancillas:
        # CircuitComposition.MakeSharedAncillaOp needs Ctl, which measurement-based synthesis lacks.
        context = get_qsharp_context()
        if not hasattr(context.code, "_TestWithPhaseGradient"):
            context.eval(
                "function _TestWithPhaseGradient(op : Qubit[] => Unit is Adj, numAncillas : Int) : Qubit[] => Unit {"
                " (qs) => { within {"
                " QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState(qs[Length(qs) - numAncillas...]);"
                " } apply { op(qs); } } }"
            )
        op = context.code._TestWithPhaseGradient(op, num_ancillas)
    assert circuit.num_qubits == num_qubits + num_ancillas
    reverse = _bit_reversal(num_qubits)
    initial = np.zeros(1 << num_qubits)
    initial[reverse[: len(circuit_input)]] = circuit_input
    ancilla_zero = np.eye(1, 1 << num_ancillas).ravel()
    output = apply_operation(op, np.kron(initial, ancilla_zero)).reshape(1 << num_qubits, 1 << num_ancillas)
    np.testing.assert_allclose(output[:, 1:], 0.0, atol=1e-8, err_msg="phase gradient was not restored")
    # Measurement-based unlookups leave a random global sign.
    infidelity = 1.0 - abs(np.vdot(matrix @ coefficients, output[reverse, 0])) ** 2
    assert infidelity < _INFIDELITY_TOLERANCE, f"infidelity {infidelity:.2e}"


@pytest.mark.parametrize(
    ("name", "matrix"),
    [
        *[
            (_DENSE, ortho_group.rvs(1 << n, random_state=10 * n + m)[:, :m])
            for n, m in [(1, 1), (2, 1), (2, 3), (3, 2), (3, 5), (4, 4), (4, 16)]
        ],
        (_DENSE, _block_sparse([4, 2, 1, 1], seed=4)[:, :3]),
        *[
            (_BLOCK_SPARSE, _block_sparse(sizes, seed=len(sizes) + m)[:, :m])
            for sizes, m in [([2, 4, 1, 1], 8), ([2, 4, 1, 1], 3), ([1] * 8, 8), ([4, 4, 3, 2, 1, 1, 1], 5), ([2], 1)]
        ],
        (_BLOCK_SPARSE, _block_sparse([4, 4, 3, 2, 1, 1, 1], seed=16).toarray()),
        (_BLOCK_SPARSE, ortho_group.rvs(4, random_state=8)),
        (
            _BLOCK_SPARSE,
            sparse.block_diag([sparse.coo_array(ortho_group.rvs(4, random_state=s)) for s in (1, 2)], format="csc"),
        ),
    ],
)
def test_realizes_matrix(name, matrix):
    """Isometries and unitaries in dense or sparse storage are realized on the leading columns."""
    circuit, right_factor = create("circuit_mapper", name).run(_representation(matrix))
    assert right_factor is None
    _assert_realizes(circuit, matrix, seed=matrix.shape[1])


@pytest.mark.parametrize(
    ("name", "matrix"),
    [
        (_DENSE, ortho_group.rvs(8, random_state=3)[:, :2]),
        (_BLOCK_SPARSE, _block_sparse([2, 4, 1, 1], seed=4)),
        (_BLOCK_SPARSE, np.eye(8)),
    ],
)
def test_exports_qir(name, matrix):
    """Circuits export to QIR on the default Adaptive_RIF target, so no qubit allocation depends on a measurement."""
    circuit, _ = create("circuit_mapper", name).run(_representation(matrix))
    assert str(circuit.get_qir())


@pytest.mark.parametrize(
    ("name", "num_input_qubits"), [(_DENSE, 2), (_DENSE, 4), (_BLOCK_SPARSE, 1), (_BLOCK_SPARSE, 3)]
)
def test_explicit_input_register(name, num_input_qubits):
    """Any valid input width realizes the matrix, and the block-sparse mapper may add more than two qubits."""
    matrix = _block_sparse([4, 4, 3, 2, 1, 1, 1], seed=6)[:, :2]
    with pytest.warns(UserWarning, match="4-qubit synthesis to QIR"):
        circuit, _ = create("circuit_mapper", name, num_input_qubits=num_input_qubits).run(_representation(matrix))
    assert circuit._qsharp_factory.parameter["synthesis"]["numAddedQubits"] == 4 - num_input_qubits
    _assert_realizes(circuit, matrix, seed=num_input_qubits)


@pytest.mark.parametrize("name", [_DENSE, _BLOCK_SPARSE])
def test_shared_phase_gradient(name):
    """Without its own gradient the operation acts on [target | gradient] and restores the gradient."""
    matrix = _block_sparse([2, 4, 1, 1], seed=11)[:, :2]
    mapper = create("circuit_mapper", name, allocate_phase_gradient=False, rotation_bit_precision=8)
    circuit, _ = mapper.run(_representation(matrix))
    assert circuit.metadata.num_phase_gradient_ancillas == 8
    _assert_realizes(circuit, matrix, seed=11)


@pytest.mark.parametrize(
    "matrix",
    [
        ortho_group.rvs(4, random_state=4)[:, :2],
        ortho_group.rvs(8, random_state=12)[:, :4],
        ortho_group.rvs(16, random_state=12)[:, :3],
        np.array([[-0.6], [0.8]]),
        np.array([[-0.5], [0.5], [0.5], [0.5]]),
    ],
)
def test_omit_right_factor(matrix):
    """The dense circuit realizes ``M``, and without ``V`` it maps ``V a`` to ``M a``."""
    representation = _representation(matrix)
    full, factor = create("circuit_mapper", _DENSE).run(representation)
    assert factor is None
    _assert_realizes(full, matrix, seed=0)
    circuit, right_factor = create("circuit_mapper", _DENSE, omit_right_factor=True).run(representation)
    assert right_factor is not None
    np.testing.assert_allclose(right_factor.T @ right_factor, np.eye(matrix.shape[1]), atol=1e-12)
    _assert_realizes(circuit, matrix, seed=1, preimage=right_factor)


def test_no_ancilla_has_no_right_factor():
    """When no ancilla is added there is no input-side factor to omit."""
    matrix = ortho_group.rvs(4, random_state=5)[:, :3]
    circuit, right_factor = create("circuit_mapper", _DENSE, omit_right_factor=True).run(_representation(matrix))
    assert right_factor is None
    _assert_realizes(circuit, matrix, seed=3)


def test_cached_synthesis_preserves_right_factor(tmp_path):
    """Caching the pair preserves the matching factor separately from the compiled circuit."""
    mapper = create("circuit_mapper", _DENSE, omit_right_factor=True)
    unitary = _representation(ortho_group.rvs(4, random_state=15)[:, :2])
    circuit, factor = mapper.run(unitary, cache=tmp_path)
    restored, restored_factor = mapper.run(unitary, cache=tmp_path)
    assert isinstance(restored, Circuit)
    assert restored.has_external_qir
    assert restored.content_hash() == circuit.content_hash()
    np.testing.assert_array_equal(restored_factor, factor)


@pytest.mark.parametrize(
    ("name", "settings"), [(_DENSE, {}), (_DENSE, {"omit_right_factor": True}), (_BLOCK_SPARSE, {})]
)
def test_adjoint_inverts(qsharp_test_context, qsharp_test_utils, name, settings):
    """The adjoint maps ``M a`` back to the zero-padded input ``a``, or ``V a`` when ``V`` is omitted."""
    matrix = ortho_group.rvs(8, random_state=21)[:, :2]
    representation = _representation(matrix)
    coefficients = np.random.default_rng(21).normal(size=2)
    coefficients /= np.linalg.norm(coefficients)
    reverse = _bit_reversal(3)
    with use_qsharp_context(qsharp_test_context):
        circuit, factor = create("circuit_mapper", name, **settings).run(representation)
        op = qsharp_test_utils.IsometrySynthesisTests.TestMakeAdjointOp(circuit._qsharp_op)
        output = apply_operation(op, (matrix @ coefficients)[reverse])
    expected = np.zeros(8)
    expected[: len(coefficients)] = coefficients if factor is None else factor @ coefficients
    assert abs(np.vdot(expected, output[reverse])) ** 2 > 1 - _INFIDELITY_TOLERANCE


def test_signed_permutation_needs_no_rotations():
    """One-by-one blocks leave only the permutations and the signs."""
    rows, columns, angles, _ = block_sparse_isometry_synthesis(
        sparse.csc_array(np.diag([1.0, -1.0, 1.0, -1.0])[[2, 0, 3, 1]])
    )
    assert angles.shape == (0, 3)
    assert len(columns) == len(rows) == 4


def test_identity_skips_permutations():
    """The identity skips its identity permutation lookups, leaving at most one Toffoli."""
    circuit, _ = create("circuit_mapper", _BLOCK_SPARSE).run(_representation(np.eye(8)))
    counts = circuit.estimate().logical_counts
    assert counts["cczCount"] + counts["ccixCount"] <= 1


@pytest.mark.parametrize("duplicates", ["split", "cancelling"])
def test_duplicate_entries_are_summed(duplicates):
    """Duplicates sum as in SciPy: ``2v`` and ``-v`` give ``v``, and ``+1``, ``-1`` pairs couple no blocks."""
    matrix = _block_sparse([2, 4, 1, 1], seed=4)
    entries = matrix.tocoo()
    rows, columns, data = entries.row, entries.col, entries.data
    if duplicates == "split":
        rows, columns, data = np.tile(rows, 2), np.tile(columns, 2), np.concatenate([2.0 * data, -data])
    else:
        lone = np.flatnonzero(np.diff(matrix.indptr) == 1)[0]
        pairs = np.repeat(np.delete(np.arange(matrix.shape[1]), lone), 2)
        rows = np.concatenate([rows, np.full_like(pairs, matrix.indices[matrix.indptr[lone]])])
        columns = np.concatenate([columns, pairs])
        data = np.concatenate([data, np.tile([1.0, -1.0], matrix.shape[1] - 1)])
    order = np.lexsort((rows, columns))
    indptr = np.searchsorted(columns[order], np.arange(matrix.shape[1] + 1))
    stored = sparse.csc_array((data[order], rows[order], indptr), shape=matrix.shape)
    assert not stored.has_canonical_format
    for expected, actual in zip(
        block_sparse_isometry_synthesis(matrix), block_sparse_isometry_synthesis(stored), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", [_DENSE, _BLOCK_SPARSE])
def test_rejects_unsupported_containers(name):
    """Only unitary matrix containers can be synthesized."""
    unitary = UnitaryRepresentation(PauliProductFormulaContainer([ExponentiatedPauliTerm({0: "X"}, 0.1)], 1, 1))
    with pytest.raises(ValueError, match="unitary_matrix"):
        create("circuit_mapper", name).run(unitary)


@pytest.mark.parametrize(
    ("name", "num_qubits", "num_columns", "num_input_qubits"),
    [(_DENSE, 3, 5, 2), (_DENSE, 4, 2, 1), (_DENSE, 2, 2, 3), (_BLOCK_SPARSE, 3, 5, 2), (_BLOCK_SPARSE, 2, 2, 3)],
)
def test_rejects_invalid_input_register(name, num_qubits, num_columns, num_input_qubits):
    """The input register must hold the columns and fit the target, and the dense mapper adds at most two qubits."""
    mapper = create("circuit_mapper", name, num_input_qubits=num_input_qubits)
    with pytest.raises(ValueError, match="num_input_qubits"):
        mapper.run(_representation(np.eye(1 << num_qubits)[:, :num_columns]))


def _ry_product_state(angles: list[float]) -> np.ndarray:
    """Return the big-endian state of Ry(angle) on each qubit, first qubit most significant."""
    state = np.ones(1)
    for angle in angles:
        state = np.kron(state, [np.cos(angle / 2), np.sin(angle / 2)])
    return state


class TestGivensNetwork:
    """``ApplyRealUnitaryViaGivens`` applies rotations, signs and controls."""

    # 6 rotation bits resolve each angle to O(2^-6), bounding the infidelity at O(2^-12).
    _ROTATION_BITS = 6

    def _run(
        self, qsharp_test_context, qsharp_test_utils, givens, prep_angles, controls, inverse=False, bits=_ROTATION_BITS
    ):
        op = qsharp_test_utils.UnitarySynthesisTests.TestMakeGivensOp(
            givens, prep_angles, list(controls), bits, inverse
        )
        num_controls, num_target = len(controls), len(prep_angles)
        state = np.array(dump_operation_on_state(op, num_controls + num_target, context=qsharp_test_context))
        control_value = sum(1 << (num_controls - 1 - k) for k, bit in enumerate(controls) if bit)
        state = state.reshape(1 << num_controls, 1 << num_target)
        np.testing.assert_allclose(np.delete(state, control_value, axis=0), 0.0, atol=1e-10)
        return state[control_value]

    @pytest.mark.parametrize(
        ("givens", "prep_angles", "controls", "inverse", "bits"),
        [
            (
                {"layerAngles": [[0.4], [0.9]], "layerShifted": [False, True], "phases": [True, False, True, False]},
                [1.1, 0.7],
                (),
                False,
                _ROTATION_BITS,
            ),
            (
                {"layerAngles": [[0.6]], "layerShifted": [True], "phases": [False] * 4},
                [0.8, 1.3],
                (True,),
                False,
                _ROTATION_BITS,
            ),
            (
                {"layerAngles": [[0.6]], "layerShifted": [True], "phases": [False] * 4},
                [0.8, 1.3],
                (False,),
                False,
                _ROTATION_BITS,
            ),
            (
                {
                    "layerAngles": [[0.4, 0.2], [0.9], [0.3, 0.7], [0.5]],
                    "layerShifted": [False, True, False, True],
                    "phases": [True, False, False, True, False, True, True, False],
                },
                [1.1, 0.7, 0.4],
                (),
                True,
                _ROTATION_BITS,
            ),
            # 5-bit angles are exact, and 32-word layers load them through a swap network.
            (
                {
                    "layerAngles": [
                        (np.pi / 16 * ((5 * np.arange(32) + 3) % 32)).tolist(),
                        (np.pi / 16 * ((7 * np.arange(31) + 1) % 32)).tolist(),
                    ],
                    "layerShifted": [False, True],
                    "phases": (np.arange(64) % 3 == 0).tolist(),
                },
                [1.1, 0.7, 0.4, 0.9, 1.3, 0.2],
                (),
                False,
                5,
            ),
        ],
        ids=["signed-two-layer", "shifted-control-on", "shifted-control-off", "adjoint", "swap-network"],
    )
    def test_matches_reconstruction(
        self, qsharp_test_context, qsharp_test_utils, givens, prep_angles, controls, inverse, bits
    ):
        """The network, or its adjoint, matches its dense reconstruction exactly when every control is set."""
        state = self._run(qsharp_test_context, qsharp_test_utils, givens, prep_angles, controls, inverse, bits)
        # Reconstruct D L_{m-1} ... L_0, most significant qubit first.
        unitary = np.eye(len(givens["phases"]))
        for angles, shifted in zip(givens["layerAngles"], givens["layerShifted"], strict=True):
            upper = int(shifted) + 2 * np.arange(len(angles))
            cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
            first, second = unitary[upper], unitary[upper + 1]
            unitary[upper], unitary[upper + 1] = cosine * first - sine * second, sine * first + cosine * second
        unitary *= np.where(givens["phases"], -1.0, 1.0)[:, None]
        initial = _ry_product_state(prep_angles)
        expected = (unitary.T if inverse else unitary) @ initial if all(controls) else initial
        assert abs(np.vdot(expected, state)) ** 2 > 1 - 1e-3

    @pytest.mark.parametrize(
        ("prep_angles", "controls"),
        [
            ([0.8, 1.3], ()),
            ([0.8, 1.3], (True,)),
            ([0.8], (False,)),
            ([0.8], (True,) * 20),
            ([0.8], (True,) * 19 + (False,)),
        ],
        ids=["uncontrolled", "control-on", "control-off", "20-controls-on", "last-of-20-off"],
    )
    def test_global_sign(self, qsharp_test_context, qsharp_test_utils, prep_angles, controls):
        """``D = -I`` negates every amplitude, with the exact global phase, whenever every control is set."""
        givens = {"layerAngles": [], "layerShifted": [], "phases": [True] * (1 << len(prep_angles))}
        state = self._run(qsharp_test_context, qsharp_test_utils, givens, prep_angles, controls)
        initial = _ry_product_state(prep_angles)
        np.testing.assert_allclose(state, -initial if all(controls) else initial, atol=1e-10)

    @pytest.mark.parametrize(
        ("num_register", "num_controls", "rotate"),
        [(0, 1, False), (2, 3, False), (5, 0, False), (5, 1, False), (4, 3, False), (4, 3, True)],
    )
    def test_controlled_signs(self, qsharp_test_context, qsharp_test_utils, num_register, num_controls, rotate):
        """Relative signs across control branches survive both direct and deferred sign correction."""
        rng = np.random.default_rng(10 * num_register + num_controls)
        phases = [True, *rng.integers(0, 2, (1 << num_register) - 1).astype(bool).tolist()]
        num_qubits = num_register + num_controls
        initial = rng.normal(size=1 << num_qubits)
        initial /= np.linalg.norm(initial)

        expected = initial.reshape(1 << num_controls, -1).copy()
        layers = []
        if rotate:
            layers = [[np.pi / 2]]
            expected[-1, :2] = [-expected[-1, 1], expected[-1, 0]]
        expected[-1, phases] *= -1
        givens = {"layerAngles": layers, "layerShifted": [False] * len(layers), "phases": phases}
        op = qsharp_test_utils.UnitarySynthesisTests.TestMakeGivensOp(
            givens, [0.0] * num_register, [False] * num_controls, self._ROTATION_BITS, False
        )
        with use_qsharp_context(qsharp_test_context):
            state = apply_operation(op, initial)
        if rotate:
            assert_states_match_up_to_global_phase(state, expected.ravel(), atol=1e-10)
        else:
            np.testing.assert_allclose(state, expected.ravel(), atol=1e-10)


class TestMultiplexedRy:
    """``ApplyControlledMultiplexedRy`` loads short and full tables and erases them by measurement."""

    _BITS = 6
    _ADDRESS = 7

    @pytest.mark.parametrize(
        ("address_bits", "bits", "controls"), [(3, 3, 0), (4, 4, 0), (6, 10, 1), (6, 4, 1), (7, 15, 0)]
    )
    def test_deferred_swap_width(self, qsharp_test_context, qsharp_test_utils, address_bits, bits, controls):
        """Use the narrowest permitted load within 20% of the traced minimum, including the controlled copy."""
        probe = qsharp_test_utils.UnitarySynthesisTests.TestMultiplexedRyResourceProbe
        words = np.random.default_rng(792).integers(2, size=(1 << address_bits, bits)).astype(bool).tolist()
        load = qsharp_test_utils.UnitarySynthesisTests.TestDeferredLoadResourceProbe
        costs = []
        for width in range(address_bits + 1):
            counts = qsharp_test_context.logical_counts(load, words, width, controls, address_bits)
            costs.append(counts["cczCount"] + counts["ccixCount"])
        selector = qsharp_test_context.code.QDKChemistry.Utils.UnitarySynthesis.DeferredLoadCostAndWidth
        for cap in (-1, 0, 1):
            allowed = costs if cap < 0 else costs[: cap + 1]
            threshold = 1.2 * min(allowed)
            width = next(k for k, cost in enumerate(allowed) if cost <= threshold)
            assert selector(len(words), bits, bool(controls), cap) == (costs[width], width)
            counts = qsharp_test_context.logical_counts(probe, words, cap, controls, address_bits, True)
            # The phase-gradient adder costs bits - 1 Toffolis independently of the lookup width.
            assert counts["cczCount"] + counts["ccixCount"] == costs[width] + bits - 1

    @pytest.mark.parametrize(
        ("num_words", "num_controls", "num_outer", "max_swap_bits", "inverse"),
        [
            (20, 0, -1, -1, False),
            (20, 2, -1, -1, False),
            (20, 0, -1, 2, True),
            (100, 1, -1, 1, False),
            (128, 2, -1, 0, False),
            (20, 0, 0, -1, False),
            (20, 2, 2, -1, True),
            (100, 2, 1, 1, False),
            (128, 1, 1, 0, True),
        ],
    )
    def test_matches_reference(
        self, qsharp_test_context, qsharp_test_utils, num_words, num_controls, num_outer, max_swap_bits, inverse
    ):
        """In-table addresses rotate by their word, negated in the adjoint, iff all inner and outer controls are set."""
        rng = np.random.default_rng(num_words + 10 * num_controls)
        values = rng.integers(1, 1 << self._BITS, num_words)
        words = [[bool((value >> bit) & 1) for bit in range(self._BITS)] for value in values]
        num_qubits = num_controls + self._ADDRESS + 1
        initial = rng.normal(size=1 << num_qubits)
        initial /= np.linalg.norm(initial)
        op = qsharp_test_utils.UnitarySynthesisTests.TestMakeMultiplexedRyOp(
            words, max_swap_bits, num_controls, num_outer, self._ADDRESS, inverse
        )
        with use_qsharp_context(qsharp_test_context):
            state = apply_operation(op, initial)

        # Big-endian over [controls | address | target], each register little-endian.
        expected = initial.reshape(-1, 2).copy()
        for index in range(1 << (num_qubits - 1)):
            bits = [(index >> (num_qubits - 2 - q)) & 1 for q in range(num_qubits - 1)]
            address = sum(bit << k for k, bit in enumerate(bits[num_controls:]))
            if all(bits[:num_controls]) and address < num_words:
                angle = (-1 if inverse else 1) * 4 * np.pi * values[address] / (1 << self._BITS)
                cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
                expected[index] = [[cosine, -sine], [sine, cosine]] @ expected[index]
        assert abs(np.vdot(expected.ravel(), state)) ** 2 == pytest.approx(1.0, abs=1e-10)

    @pytest.mark.parametrize(
        ("num_address", "num_words", "num_controls", "deferred", "guard_wins"),
        [(3, 2, 1, False, True), (4, 8, 0, False, True), (4, 8, 2, True, True), (3, 1, 2, True, False)],
    )
    def test_guards_short_tables_only_when_cheaper(
        self, qsharp_test_context, qsharp_test_utils, num_address, num_words, num_controls, deferred, guard_wins
    ):
        """A short table costs fewer Toffolis than zero-padded where the address guard pays off, else the same."""
        probe = qsharp_test_utils.UnitarySynthesisTests.TestMultiplexedRyResourceProbe
        words = [[bool((5 * k + 3 + b) % 3) for b in range(4)] for k in range(num_words)]
        padded = words + [[False] * 4] * ((1 << num_address) - num_words)
        short_cost, padded_cost = (
            sum(
                qsharp_test_context.logical_counts(probe, table, -1, num_controls, num_address, deferred)[key]
                for key in ("cczCount", "ccixCount")
            )
            for table in (words, padded)
        )
        assert short_cost < padded_cost if guard_wins else short_cost == padded_cost


class TestAddConstant:
    """``AddConstant`` adds a signed constant modulo the register size."""

    @pytest.mark.parametrize("width", [1, 3])
    @pytest.mark.parametrize("constant", [0, 1, -5])
    @pytest.mark.parametrize("inverse", [False, True], ids=["forward", "adjoint"])
    def test_adds_constant_modulo_width(self, qsharp_test_utils, width, constant, inverse):
        """Every little-endian starting value maps to ``value ± constant`` modulo ``2**width``."""
        results = qsharp_test_utils.ArithmeticTests.TestAddConstantTable(constant, width, inverse)
        sign = -1 if inverse else 1
        assert list(results) == [(value + sign * constant) % (1 << width) for value in range(1 << width)]


class TestDeferredPermutation:
    """The deferred permutation and its sign correction preserve coherence."""

    @pytest.mark.parametrize(
        ("num_bits", "max_swap_bits"), [(1, -1), (2, -1), (3, -1), (4, -1), (7, -1), (7, 1), (7, 0)]
    )
    @pytest.mark.parametrize("inverse", [False, True], ids=["forward", "inverse"])
    def test_permutes_superposition(self, qsharp_test_context, qsharp_test_utils, num_bits, max_swap_bits, inverse):
        """The lookup, swap and measurement-based unlookup apply the permutation, or its inverse, exactly."""
        rng = np.random.default_rng(num_bits)
        reverse = _bit_reversal(num_bits)
        # Each repetition exercises the phase fix-up on new unlookup measurement outcomes; the identity skips it.
        for repetition in range(5):
            permutation = rng.permutation(1 << num_bits).tolist() if repetition else list(range(1 << num_bits))
            angles = rng.uniform(0.2, np.pi - 0.2, num_bits).tolist()
            amplitudes = _ry_product_state(angles[::-1])
            expected = np.zeros_like(amplitudes)
            if inverse:
                expected = amplitudes[permutation]
            else:
                expected[permutation] = amplitudes

            op = qsharp_test_utils.IsometrySynthesisTests.TestMakePermutationOp(
                permutation, angles, max_swap_bits, inverse
            )
            state = np.array(dump_operation_on_state(op, num_bits, context=qsharp_test_context))[reverse]
            assert_states_match_up_to_global_phase(state, expected, atol=1e-10)
