"""Tests for the QSVT circuit, including its unnormalized, signed success block."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from collections.abc import Callable
from math import pi, sqrt
from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.polynomial import chebyshev
from qdk import Context, TargetProfile
from qdk.test_utils import dump_operation_on_state

from qdk_chemistry.algorithms import create
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.qsvt import synthesize_qsvt_phases
from qdk_chemistry.data import AlgorithmRef, Circuit, QubitOperator, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.qsvt import QSVTContainer
from qdk_chemistry.utils.qsharp import create_qsharp_context, use_qsharp_context


def _hamiltonian(scale: float = 1.0) -> QubitOperator:
    return QubitOperator(["I", "X", "Y", "Z"], np.array([0.5 * scale, scale, -2.0 * scale, 6e-13]))


def test_qsvt_representation(tmp_path: Path) -> None:
    """Scale, sign, and phases survive JSON/HDF5 without changing the wrapped LCU format."""
    phases = [0.0, pi / 3]
    builder = create("hamiltonian_unitary_builder", "qsvt", phases=phases)
    representation = builder.run(_hamiltonian())
    phases[0] = 4.0
    container = representation.get_container()
    assert isinstance(container, QSVTContainer)
    assert container.input_scale == 3.5
    assert container.phases == (0.0, pi / 3)
    assert container.num_queries == 1
    assert container.num_qubits == 4
    assert container.num_system_qubits == 1
    assert (
        container.block_encoding.to_json() == create("hamiltonian_unitary_builder", "lcu").run(_hamiltonian()).to_json()
    )
    scaled = builder.run(_hamiltonian(2.0)).get_container()
    assert scaled.input_scale == 7.0
    assert container.content_hash() != scaled.content_hash()
    assert container.content_hash() != QSVTContainer(container.block_encoding, 3.5, [pi / 3, 0.0]).content_hash()
    with h5py.File(tmp_path / "filter.h5", "w") as group:
        representation.to_hdf5(group)
        restored = UnitaryRepresentation.from_hdf5(group)
    assert restored.content_hash() == representation.content_hash()
    payload = representation.to_json()
    assert UnitaryRepresentation.from_json(payload).content_hash() == representation.content_hash()
    with pytest.raises(ValueError, match="convention"):
        UnitaryRepresentation.from_json(payload | {"convention": "other"})


@pytest.mark.parametrize("phases", [[], [np.nan], [np.inf]])
def test_invalid_qsvt_phases(phases: list[float]) -> None:
    """Invalid raw angles must not reach a quantum operation."""
    with pytest.raises(ValueError, match="phases"):
        create("hamiltonian_unitary_builder", "qsvt", phases=phases).run(_hamiltonian())


@pytest.mark.parametrize(
    ("nested", "message"),
    [
        ("qsvt", "LCU"),
        ("trotter", "LCU"),
        ({"quantum_walk": True}, "plain"),
        ({"power": 2}, "plain"),
        ({"tolerance": 4.0}, "norm"),
    ],
)
def test_nested_lcu_settings(nested: str | dict, message: str) -> None:
    """Reject incompatible or recursive encodings, and honor the selected child's settings."""
    name, settings = (nested, {}) if isinstance(nested, str) else ("lcu", nested)
    reference = AlgorithmRef("hamiltonian_unitary_builder", name, **settings)
    builder = create("hamiltonian_unitary_builder", "qsvt", phases=[0.0], block_encoding_builder=reference)
    with pytest.raises(ValueError, match=message):
        builder.run(_hamiltonian())


def _success_block(
    context: Context, operation: Callable, width: int, gradient: int = 0, num_system_qubits: int = 1
) -> np.ndarray:
    """Extract the complex block for every system column in a single phase-referenced simulation."""
    code = context.code.QDKChemistry
    probe = code.TestUtils.QSVTTests.ReferenceBlock(
        operation, num_system_qubits, gradient, code.Utils.PhaseGradient.PreparePhaseGradientState
    )
    dimension = 2**num_system_qubits
    state = dump_operation_on_state(probe, width + 1 + num_system_qubits, context=context)
    zero_ancilla_rows = np.arange(dimension) << (width - num_system_qubits)
    columns = np.asarray(state).reshape(2, 2**width, dimension)[:, zero_ancilla_rows, :]
    anchor = columns[0, 0, 0]
    np.testing.assert_allclose(abs(anchor), 2 ** (-(num_system_qubits + 1) / 2), atol=1e-12)
    np.testing.assert_allclose(columns[0] / anchor, np.eye(dimension), atol=1e-12)
    return columns[1] / anchor


@pytest.mark.parametrize("phases", [(0.0, pi / 3), (0.0, 0.0), (pi / 3,)])
def test_native_phases_empty_block(qsharp_test_context: Context, phases: tuple[float, ...]) -> None:
    """An empty projector controls unconditionally, preserving a signed imaginary Pauli response."""
    code = qsharp_test_context.code.QDKChemistry
    operation = code.Utils.QSVT.MakeQSVTOp(code.TestUtils.QSVTTests.NegativeY, list(phases), 1, 0)
    negative_y = np.array([[0, 1j], [-1j, 0]])
    expected = negative_y * np.cos(sum(phases)) if len(phases) == 2 else np.eye(2) * np.cos(phases[0])
    np.testing.assert_allclose(_success_block(qsharp_test_context, operation, 2), expected, atol=1e-12)


def test_alternates_oracle_and_adjoint(qsharp_test_context: Context) -> None:
    """The bare rotation encodes I/2 but is not self-adjoint; repeating it would give the wrong block."""
    code = qsharp_test_context.code.QDKChemistry
    operation = code.Utils.QSVT.MakeQSVTOp(code.TestUtils.QSVTTests.NonSelfAdjointBlock, [0.0, pi / 2, -pi / 2], 1, 1)
    np.testing.assert_allclose(_success_block(qsharp_test_context, operation, 3), -0.5 * np.eye(2), atol=1e-12)


@pytest.mark.parametrize("select_method", ["unary_iteration", "multi_controlled"])
def test_synthesized_cubic_circuit(qsharp_test_context: Context, select_method: str) -> None:
    """Synthesis -> registered builder -> registered PSP/QSVT mappers -> complex circuit success block."""
    plan = synthesize_qsvt_phases([0.0, 0.25, 0.0, 0.25])
    reference = AlgorithmRef("circuit_mapper", "prepare_select_prepare", select_method=select_method)
    representation = create("hamiltonian_unitary_builder", "qsvt", phases=list(plan.phases)).run(_hamiltonian())
    with use_qsharp_context(qsharp_test_context):
        circuit = create("circuit_mapper", "qsvt", block_encoding_mapper=reference).run(representation)
    assert circuit.metadata.success_zero_qubits == (1, 2, 3)
    assert circuit.metadata.num_phase_gradient_ancillas == 0
    assert circuit.num_qubits == 4
    signal = np.array([[0.5, 1 + 2j], [1 - 2j, 0.5]]) / 3.5
    actual = _success_block(qsharp_test_context, circuit._qsharp_op, circuit.num_qubits)
    assert np.linalg.norm(actual - (signal @ signal @ signal - signal / 2), ord=2) <= plan.residual + 1e-10


@pytest.mark.parametrize("coefficients", [(0.0, 0.25, 0.0, 0.25), (0.2, 0.0, -0.3, 0.0, 0.4)])
def test_two_qubit_success_block(qsharp_test_context: Context, coefficients: tuple[float, ...]) -> None:
    """A Hamiltonian that changes under qubit exchange fixes the order of the system register."""
    labels, weights = ["IX", "YI", "ZZ", "XY"], np.array([0.7, -0.4, 0.2, 0.3])
    plan = synthesize_qsvt_phases(coefficients)
    representation = create("hamiltonian_unitary_builder", "qsvt", phases=list(plan.phases)).run(
        QubitOperator(labels, weights)
    )
    with use_qsharp_context(qsharp_test_context):
        circuit = create("circuit_mapper", "qsvt").run(representation)
    paulis = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1.0, -1.0]),
    }
    # The last label character acts on qubit 0, which the probe makes the most significant bit.
    terms = [w * np.kron(paulis[label[1]], paulis[label[0]]) for label, w in zip(labels, weights, strict=True)]
    energies, vectors = np.linalg.eigh(np.sum(terms, axis=0) / np.abs(weights).sum())
    expected = (vectors * chebyshev.chebval(energies, coefficients)) @ vectors.conj().T
    actual = _success_block(qsharp_test_context, circuit._qsharp_op, circuit.num_qubits, num_system_qubits=2)
    assert np.linalg.norm(actual - expected, ord=2) <= plan.residual + 1e-10


@pytest.mark.parametrize("prepare", ["alias_sampling", "qrom"])
def test_table_backed_prepare(qsharp_test_context: Context, prepare: str) -> None:
    """Test p(A_impl) independently of the finite-precision approximation A_impl to H/alpha."""
    precision = 4
    setting = "bits_precision" if prepare == "alias_sampling" else "rotation_bit_precision"
    prepare_ref = AlgorithmRef("state_prep", prepare, **{setting: precision})
    reference = AlgorithmRef("circuit_mapper", "prepare_select_prepare", prepare=prepare_ref)
    rep = create("hamiltonian_unitary_builder", "qsvt", phases=[0.0, pi / 2, -pi / 2]).run(_hamiltonian())
    inner_mapper = create("circuit_mapper", "prepare_select_prepare", prepare=prepare_ref)
    mapper = create("circuit_mapper", "qsvt", block_encoding_mapper=reference)
    with use_qsharp_context(qsharp_test_context):
        with pytest.warns(UserWarning, match="QIR"):
            inner = inner_mapper.run(UnitaryRepresentation(rep.get_container().block_encoding))
        with pytest.warns(UserWarning, match="QIR"):
            circuit = mapper.run(rep)
    gradient = circuit.metadata.num_phase_gradient_ancillas
    assert gradient == (0 if prepare == "alias_sampling" else precision)
    assert circuit.num_qubits == inner.num_qubits + 1
    assert circuit.metadata.success_zero_qubits == tuple(range(1, circuit.num_qubits - gradient))
    num_address = rep.get_container().block_encoding.num_prepare_ancillas
    if prepare == "alias_sampling":
        assert len(circuit.metadata.success_zero_qubits) > num_address + 1
    encoded = _success_block(qsharp_test_context, inner._qsharp_op, inner.num_qubits, gradient)
    target = np.array([[0.5, 1 + 2j], [1 - 2j, 0.5]]) / 3.5
    # QROM rounds a half-angle by at most pi/2**precision per level, in PREPARE and its inverse.
    bound = (1 if prepare == "alias_sampling" else 2 * num_address * pi) / 2**precision
    assert np.linalg.norm(encoded - target, ord=2) <= bound + 1e-10
    actual = _success_block(qsharp_test_context, circuit._qsharp_op, circuit.num_qubits, gradient)
    np.testing.assert_allclose(actual, 2 * encoded @ encoded - np.eye(2), atol=1e-10, rtol=0.0)
    assert circuit.estimate().logical_counts["numQubits"] >= circuit.num_qubits
    shots = create("circuit_executor", "qdk_sparse_state_simulator", seed=42).run(circuit, 3)
    assert sum(shots.bitstring_counts.values()) == 3
    assert all(len(bits) == circuit.num_qubits - gradient for bits in shots.bitstring_counts)


@pytest.mark.parametrize("profile", [TargetProfile.Adaptive_RIF, TargetProfile.Base])
def test_dense_one_attempt_export_and_cost(profile: TargetProfile, tmp_path: Path) -> None:
    """Compile an actual one-attempt dense filter, including its outputs but no diagnostic qubits."""
    with use_qsharp_context(create_qsharp_context(target_profile=profile)):
        rep = create("hamiltonian_unitary_builder", "qsvt", phases=[0.0, pi / 3]).run(_hamiltonian())
        circuit = create("circuit_mapper", "qsvt").run(rep)
        assert "__quantum__" in str(circuit.get_qir())
        logical = circuit.estimate().logical_counts
        assert logical["numQubits"] >= circuit.num_qubits
        assert logical["measurementCount"] >= len(circuit.metadata.success_zero_qubits)
        assert circuit.from_json(circuit.to_json()).metadata == circuit.metadata
        with h5py.File(tmp_path / "compiled.h5", "w") as group:
            circuit.to_hdf5(group)
            assert circuit.from_hdf5(group).metadata == circuit.metadata


def test_heralded_shots() -> None:
    """For -Y/2 on |0>, one quarter of attempts succeed and every retained system reads one."""
    rep = create("hamiltonian_unitary_builder", "qsvt", phases=[0.0, pi / 3]).run(
        QubitOperator(["Y"], np.array([-2.0]))
    )
    circuit = create("circuit_mapper", "qsvt").run(rep)
    shots = 512
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=42).run(circuit, shots).bitstring_counts
    accepted = {
        bits: count
        for bits, count in counts.items()
        if all(bits[-1 - index] == "0" for index in circuit.metadata.success_zero_qubits)
    }
    assert abs(sum(accepted.values()) / shots - 0.25) < 5 * sqrt(0.25 * 0.75 / shots)
    assert all(bits[-1] == "1" for bits in accepted)


@pytest.mark.parametrize("name", ["qsvt", "pauli_sequence", "sossa"])
def test_incompatible_nested_mapper(name: str) -> None:
    """Do not recurse into QSVT or silently substitute another mapper."""
    unitary = create("hamiltonian_unitary_builder", "qsvt", phases=[0.0]).run(_hamiltonian())
    mapper = create("circuit_mapper", "qsvt", block_encoding_mapper=AlgorithmRef("circuit_mapper", name))
    with pytest.raises(ValueError, match="block_encoding_mapper"):
        mapper.run(unitary)


@pytest.mark.parametrize("queries", [0, 3, 4])
def test_query_count(qsharp_test_context: Context, queries: int) -> None:
    """Both flag branches share each oracle call; a constant uses no query."""
    code = qsharp_test_context.code.QDKChemistry
    counts = qsharp_test_context.logical_counts(
        code.Utils.QSVT.MakeQSVTCircuit, code.TestUtils.QSVTTests.QueryMarker, [0.0] * (queries + 1), 1, 0, 0
    )
    assert counts["tCount"] == queries


def test_estimate_cache_keeps_functor_costs(qsharp_test_context: Context) -> None:
    """Forward, adjoint and controlled calls keep their own costs, even when the adjoint is traced first."""
    code = qsharp_test_context.code.QDKChemistry
    probes = code.TestUtils.QSVTTests
    cached = code.Utils.CircuitComposition.MakeEstimateCachedOp("marker", probes.AsymmetricMarker)
    expected = dict(qsharp_test_context.logical_counts(probes.FunctorPattern, probes.AsymmetricMarker))
    actual = dict(qsharp_test_context.logical_counts(probes.FunctorPattern, cached))
    # Rotation depth is a layering heuristic; caching layers each traced call in isolation.
    del expected["rotationDepth"], actual["rotationDepth"]
    assert actual == expected


@pytest.mark.parametrize("power", [0, 1, 5])
def test_repeated_op_adjoint_first(qsharp_test_context: Context, power: int) -> None:
    """An adjoint-first trace must charge every repetition at the cost of the requested functor."""
    code = qsharp_test_context.code.QDKChemistry
    probes = code.TestUtils.QSVTTests
    repeated = code.Utils.CircuitComposition.MakeRepeatedOp("repeated-marker", probes.AsymmetricMarker, power)
    counts = qsharp_test_context.logical_counts
    assert counts(probes.ApplyAdjointOnce, repeated)["tCount"] == 3 * power
    single = counts(probes.FunctorPattern, probes.AsymmetricMarker)
    mixed = counts(probes.FunctorPattern, repeated)
    for key in ("tCount", "cczCount", "ccixCount", "rotationCount", "measurementCount"):
        assert mixed[key] == power * single[key]


@pytest.mark.parametrize("fast", [False, True], ids=["default", "fast-standalone"])
def test_qsvt_estimate_modes(qsharp_test_context: Context, fast: bool) -> None:
    """Only a standalone fast estimate may replay costs; composed filters must account for live scratch."""
    code = qsharp_test_context.code.QDKChemistry
    phases = [0.1] * 31
    rep = create("hamiltonian_unitary_builder", "qsvt", phases=phases).run(_hamiltonian())
    with use_qsharp_context(qsharp_test_context):
        encoding = UnitaryRepresentation(rep.get_container().block_encoding)
        block = create("circuit_mapper", "prepare_select_prepare").run(encoding)
        mapper = create("circuit_mapper", "qsvt")
        if fast:
            mapper.settings().set("cache_oracle_estimates", True)
        circuit = mapper.run(rep)

    assert block.num_qubits is not None
    layout = (phases, 1, block.num_qubits - 1)
    oracle = block._qsharp_op
    standalone_oracle = code.Utils.CircuitComposition.MakeEstimateCachedOp("reference", oracle) if fast else oracle
    counts = qsharp_test_context.logical_counts
    expected = counts(code.Utils.QSVT.MakeQSVTCircuit, standalone_oracle, *layout, 0)
    assert dict(circuit.estimate().logical_counts) == dict(expected)

    width = block.num_qubits + 1
    run_both = code.TestUtils.QSVTTests.RunBoth
    raw = code.Utils.QSVT.MakeQSVTOp(oracle, *layout)
    expected_pair = counts(run_both, raw, width, raw, width)
    actual_pair = counts(run_both, circuit._qsharp_op, width, circuit._qsharp_op, width)
    assert dict(actual_pair) == dict(expected_pair)


def test_estimate_cache_separates_oracles(qsharp_test_context: Context) -> None:
    """Fast standalone factories for distinct oracles must not share a gate-count cache entry."""
    code = qsharp_test_context.code.QDKChemistry
    builder = create("hamiltonian_unitary_builder", "qsvt", phases=[0.1, 0.2, 0.3])
    multi_controlled = AlgorithmRef("circuit_mapper", "prepare_select_prepare", select_method="multi_controlled")
    larger = QubitOperator(["XX", "ZI", "IY", "YZ", "ZZ"], np.arange(1.0, 6.0))
    with use_qsharp_context(qsharp_test_context):
        fast_mapper = create("circuit_mapper", "qsvt", cache_oracle_estimates=True)
        reference = fast_mapper.run(builder.run(_hamiltonian()))
        others = [
            fast_mapper.run(builder.run(larger)),
            create("circuit_mapper", "qsvt", block_encoding_mapper=multi_controlled, cache_oracle_estimates=True).run(
                builder.run(_hamiltonian())
            ),
        ]
    keys = ("tCount", "cczCount", "ccixCount", "rotationCount", "measurementCount")

    def counts(*circuits: Circuit) -> np.ndarray:
        arguments: list = []
        for circuit in circuits:
            assert circuit._qsharp_factory is not None
            assert circuit.num_qubits is not None
            arguments += [circuit._qsharp_factory.parameter["blockEncoding"], circuit.num_qubits - 1]
        arguments += [code.Utils.PrepSelPrep.NoOpPrepare, 0] * (2 - len(circuits))
        logical = qsharp_test_context.logical_counts(code.TestUtils.QSVTTests.RunBoth, *arguments)
        return np.array([logical[key] for key in keys])

    for other in others:
        assert np.any(counts(reference) != counts(other))
        np.testing.assert_array_equal(counts(reference, other), counts(reference) + counts(other))


def test_qsvt_rejects_untransformed_representation_and_outer_power() -> None:
    """An ordinary LCU remains a distinct operation; the outer algorithm does not implement powers."""
    with pytest.raises(ValueError, match="QSVT representation"):
        create("circuit_mapper", "qsvt").run(create("hamiltonian_unitary_builder", "lcu").run(_hamiltonian()))
    with pytest.raises(ValueError, match="power=1"):
        create("hamiltonian_unitary_builder", "qsvt", phases=[0.0], power=2).run(_hamiltonian())
