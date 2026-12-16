"""Independent mathematical and wavefunction tests for the real 2-SRE backend."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from itertools import combinations, product
from math import copysign, fsum, log2
from unittest.mock import MagicMock

import numpy as np
import pytest

from qdk_chemistry import algorithms
from qdk_chemistry.algorithms import ReplicaStabilizerRenyiEntropy
from qdk_chemistry.algorithms import stabilizer_renyi_entropy as sre
from qdk_chemistry.data import (
    AmplitudeContainer,
    AmplitudeType,
    Configuration,
    ModelOrbitals,
    MPSContainer,
    MPSSite,
    StateVectorContainer,
    Wavefunction,
)
from qdk_chemistry.data import symmetry as sym
from qdk_chemistry.utils import Logger
from tests.helpers import (
    create_dense_wavefunction,
    create_h2_molecule,
    create_sparse_wavefunction,
    create_test_orbitals,
)


def _pauli_entropy(state: np.ndarray) -> float:
    """Enumerate all phase-free Paulis, including identity, for small tests only."""
    paulis = (
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    n = state.size.bit_length() - 1
    moments = []
    for factors in product(paulis, repeat=n):
        operator = np.ones((1, 1))
        for factor in factors:
            operator = np.kron(operator, factor)
        moments.append(float(abs(np.vdot(state, operator @ state)) ** 4))
    return -log2(fsum(moments) / state.size)


def _ordered_replica_moment(state: np.ndarray) -> float:
    """Sum every ordered quadruple without index permutation optimizations."""
    amplitudes = {x: float(c) for x, c in enumerate(state) if c != 0}
    return fsum(
        amplitudes[x]
        * amplitudes[y]
        * amplitudes[z]
        * amplitudes[w]
        * amplitudes.get(x ^ y ^ z, 0.0)
        * amplitudes.get(x ^ y ^ w, 0.0)
        * amplitudes.get(x ^ z ^ w, 0.0)
        * amplitudes.get(y ^ z ^ w, 0.0)
        for x, y, z, w in product(amplitudes, repeat=4)
    )


def _calculate(state, **settings):
    """Evaluate a small qubit state with the requested numerical settings."""
    algorithm = ReplicaStabilizerRenyiEntropy()
    for name, value in settings.items():
        algorithm.settings().set(name, value)
    return algorithm.run(create_dense_wavefunction(state))


@pytest.mark.parametrize(
    "state",
    [
        [1.0, 0.0],
        [0.0, -1.0],
        [1 / np.sqrt(2), 1 / np.sqrt(2)],
        [1 / np.sqrt(2), -1 / np.sqrt(2)],
        [1 / np.sqrt(2), 0.0, 0.0, 1 / np.sqrt(2)],
        [1 / np.sqrt(2), 0.0, 0.0, -1 / np.sqrt(2)],
        [0.0, 1 / np.sqrt(2), 1 / np.sqrt(2), 0.0],
        [0.0, 1 / np.sqrt(2), -1 / np.sqrt(2), 0.0],
        [0.5, 0.5, 0.5, -0.5],
        np.ones(8) / np.sqrt(8),
    ],
)
def test_stabilizer_states(state):
    """Check that computational, plus, Bell and graph stabilizers have zero magic."""
    result = _calculate(state)
    assert type(result) is float
    assert result == pytest.approx(0.0, abs=1e-12)
    assert copysign(1.0, result) == 1.0
    assert _pauli_entropy(np.asarray(state)) == pytest.approx(0.0, abs=1e-12)


def test_real_magic_state():
    """Check the analytical H-state entropy in bits."""
    state = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8)])
    result = _calculate(state)
    assert result == pytest.approx(log2(4 / 3), abs=1e-12)


@pytest.mark.parametrize("entangled", [False, True])
def test_two_qubit_magic_state(entangled):
    """Check additivity and CNOT invariance for two H-states."""
    h_state = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8)])
    state = np.kron(h_state, h_state)
    if entangled:
        state = state[[0, 3, 2, 1]]
    assert _calculate(state) == pytest.approx(2 * log2(4 / 3), abs=1e-12)
    assert _pauli_entropy(state) == pytest.approx(2 * log2(4 / 3), abs=1e-12)


@pytest.mark.parametrize("truncate", [False, True])
def test_calculation_does_not_trace_function_entry(monkeypatch, truncate):
    """Keep entropy calculation free of function-entry tracing."""
    state = np.array([0.6, -0.8])
    wavefunction = create_dense_wavefunction(state)
    if truncate:
        wavefunction = wavefunction.truncate(max_determinants=1)
    algorithm = algorithms.create("stabilizer_renyi_entropy")
    expected = 0.0 if truncate else _pauli_entropy(state)
    trace_entering = MagicMock()
    monkeypatch.setattr(Logger, "trace_entering", trace_entering)

    result = algorithm.run(wavefunction)
    trace_entering.assert_not_called()
    assert result == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", [7, 29, 91])
@pytest.mark.parametrize("support_size", [1, 2, 3, 4, 5, 8, 11, 16])
@pytest.mark.parametrize("batched", [False, True])
def test_three_independent_real_state_calculations(seed, support_size, batched, monkeypatch):
    """Compare scalar and batched evaluation with two direct mathematical references."""
    if batched:
        monkeypatch.setattr(sre, "_SCALAR_CONFIGURATION_LIMIT", 0)
    rng = np.random.default_rng(seed)
    indices = rng.choice(16, support_size, replace=False)
    coefficients = rng.standard_normal(support_size)
    coefficients /= np.linalg.norm(coefficients)
    state = np.zeros(16)
    state[indices] = coefficients
    expected = _pauli_entropy(state)
    assert -log2(_ordered_replica_moment(state)) == pytest.approx(expected, abs=1e-12)
    assert _calculate(state) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", [42, 91])
@pytest.mark.parametrize("num_configurations", [17, 24, 32])
def test_batched_replica_against_all_paulis(seed, num_configurations):
    """Check the default batched path against explicit Pauli matrices."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(32, num_configurations, replace=False)
    state = np.zeros(32)
    state[labels] = rng.standard_normal(num_configurations)
    state /= np.linalg.norm(state)
    assert _calculate(state) == pytest.approx(_pauli_entropy(state), abs=1e-12)


def test_batched_replica_large_support_with_stabilizer_factor():
    """Expand to 256 configurations without changing the independently known entropy."""
    state = np.random.default_rng(42).standard_normal(16)
    state /= np.linalg.norm(state)
    expanded = np.kron(np.ones(16) / 4, state)
    assert _calculate(expanded) == pytest.approx(_pauli_entropy(state), abs=1e-12)


@pytest.mark.parametrize("signs", [False, True])
def test_batched_replica_dense_stabilizer(signs):
    """Check large dense stabilizers with and without Clifford-generated signs."""
    state = np.ones(256) / 16
    if signs:
        state *= np.array([-1 if (x & 3) == 3 else 1 for x in range(256)])
    assert _calculate(state) == pytest.approx(0.0, abs=1e-12)


def test_batched_replica_fixed_particle_number():
    """Check a fixed-particle-number expansion against the ordered replica sum."""
    sector = [sum(1 << i for i in occupied) for occupied in combinations(range(4), 2)]
    labels = [a | (b << 4) for a in sector for b in sector]
    state = np.zeros(256)
    state[labels] = np.random.default_rng(42).standard_normal(len(labels))
    state /= np.linalg.norm(state)
    assert _calculate(state) == pytest.approx(-log2(_ordered_replica_moment(state)), abs=1e-12)


@pytest.mark.parametrize("positions", [[0, 1, 2, 3, 63], [0, 7, 63, 64, 129]])
def test_batched_replica_arbitrary_width_labels_and_input_order(positions):
    """Preserve entropy, input data and hashing when labels are wide or reordered."""
    state = np.random.default_rng(42).standard_normal(32)
    state /= np.linalg.norm(state)
    labels = [sum(((x >> i) & 1) << bit for i, bit in enumerate(positions)) for x in range(32)]
    wavefunction = create_sparse_wavefunction(max(positions) + 1, labels, state)
    original_hash = wavefunction.content_hash()
    result = ReplicaStabilizerRenyiEntropy().run(wavefunction)
    n, extracted, _ = sre._sparse_coefficients(wavefunction, normalization_tolerance=1e-12)
    assert n == max(positions) + 1
    assert extracted == labels
    assert result == pytest.approx(_pauli_entropy(state), abs=1e-12)
    permuted = create_sparse_wavefunction(max(positions) + 1, labels[::-1], state[::-1])
    assert ReplicaStabilizerRenyiEntropy().run(permuted) == result
    np.testing.assert_array_equal(wavefunction.get_coefficients(), state)
    assert wavefunction.content_hash() == original_hash


def test_batched_replica_without_distinct_xor_partners():
    """Check repeated-index contributions when distinct XOR partners are absent."""
    labels = [1 << i for i in range(24)]
    coefficients = np.random.default_rng(42).standard_normal(len(labels))
    coefficients /= np.linalg.norm(coefficients)
    fourth = [float(c) ** 4 for c in coefficients]
    expected = fsum((14 * fsum(a * b for a, b in combinations(fourth, 2)), fsum(c * c for c in fourth)))
    assert sre._replica_moment(labels, coefficients) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("gate", ["h", "cnot", "swap"])
def test_real_clifford_invariance(gate):
    """Preserve magic under real Hadamard, CNOT and SWAP transformations."""
    state = np.random.default_rng(42).standard_normal(8)
    state /= np.linalg.norm(state)
    transformed = np.empty_like(state)
    if gate == "h":
        transformed[0::2] = (state[0::2] + state[1::2]) / np.sqrt(2)
        transformed[1::2] = (state[0::2] - state[1::2]) / np.sqrt(2)
    else:
        for x, coefficient in enumerate(state):
            target = x ^ ((x & 1) << 2) if gate == "cnot" else x ^ (((x & 1) ^ ((x >> 2) & 1)) * 5)
            transformed[target] = coefficient
    assert _calculate(transformed) == pytest.approx(_calculate(state), abs=1e-12)


def test_global_sign_and_tensor_additivity():
    """Preserve global-sign invariance and entropy additivity."""
    first = np.array([np.cos(0.21), -np.sin(0.21)])
    second = np.array([np.cos(0.37), np.sin(0.37)])
    assert _calculate(-first) == pytest.approx(_calculate(first), abs=1e-12)
    assert _calculate(np.kron(first, second)) == pytest.approx(_calculate(first) + _calculate(second), abs=1e-12)


def test_sparse_input_order_and_repeated_calls():
    """Keep results independent of determinant order and previous calls."""
    labels = [1, 4, 6, 9, 15]
    coefficients = np.array([1.0, -2.0, 3.0, -4.0, 5.0]) / np.sqrt(55)
    algorithm = ReplicaStabilizerRenyiEntropy()
    first = create_sparse_wavefunction(4, labels, coefficients)
    permuted = create_sparse_wavefunction(4, labels[::-1], coefficients[::-1])
    expected = algorithm.run(first)
    algorithm.run(create_dense_wavefunction([1.0, 0.0]))
    assert algorithm.run(permuted) == expected
    assert algorithm.run(first) == expected


def test_blocked_jordan_wigner_labels():
    """Check molecular occupations against QDK's blocked alpha/beta bit ordering."""
    orbitals = create_test_orbitals(2)
    determinants = [Configuration.from_spin_half_string("20"), Configuration.from_spin_half_string("02")]
    wavefunction = Wavefunction(StateVectorContainer(np.array([0.6, -0.8]), determinants, orbitals, "electrons"))
    n, labels, coefficients = sre._sparse_coefficients(wavefunction, normalization_tolerance=1e-12)
    assert n == 4
    assert labels == [5, 10]
    np.testing.assert_array_equal(coefficients, [0.6, -0.8])
    state = np.zeros(16)
    state[[5, 10]] = coefficients
    assert ReplicaStabilizerRenyiEntropy().run(wavefunction) == pytest.approx(_pauli_entropy(state), abs=1e-12)


@pytest.mark.parametrize("labels", [[0, 1], [0, 1 << 69]])
def test_register_width_and_labels_above_int64(labels):
    """Retain empty upper modes and integer labels wider than 64 bits."""
    wavefunction = create_sparse_wavefunction(70, labels, [np.cos(np.pi / 8), np.sin(np.pi / 8)])
    n, extracted, _ = sre._sparse_coefficients(wavefunction, normalization_tolerance=1e-12)
    assert n == 70
    assert extracted == labels
    result = ReplicaStabilizerRenyiEntropy().run(wavefunction)
    assert result == pytest.approx(log2(4 / 3), abs=1e-12)


def test_every_nonzero_coefficient_reaches_kernel(monkeypatch):
    """Retain tiny nonzeros and aligned labels without modifying the supplied state."""
    wavefunction = create_dense_wavefunction([1.0, 1e-13, -2e-13, 0.0])
    original = wavefunction.get_coefficients().copy()
    original_hash = wavefunction.content_hash()
    kernel = MagicMock(wraps=sre._replica_moment)
    monkeypatch.setattr(sre, "_replica_moment", kernel)
    ReplicaStabilizerRenyiEntropy().run(wavefunction)
    labels, coefficients = kernel.call_args.args
    assert labels == [0, 1, 2]
    np.testing.assert_array_equal(coefficients, original[:3])
    np.testing.assert_array_equal(wavefunction.get_coefficients(), original)
    assert wavefunction.content_hash() == original_hash


@pytest.mark.parametrize("retained_indices", [[0], [0, 2, 3], [0, 1, 2, 3]])
def test_externally_truncated_wavefunction(retained_indices):
    """Evaluate the caller-retained normalized state without mutating its source."""
    coefficients = np.array([np.sqrt(0.75), 0.2, -0.4, np.sqrt(0.05)])
    determinants = [Configuration.from_spin_half_string(s) for s in ["20", "02", "ud", "du"]]
    wavefunction = Wavefunction(StateVectorContainer(coefficients, determinants, create_test_orbitals(2), "electrons"))
    original_hash = wavefunction.content_hash()
    truncated = wavefunction.truncate(max_determinants=len(retained_indices))
    expected = np.zeros(16)
    labels = np.array([5, 10, 9, 6])
    expected[labels[retained_indices]] = coefficients[retained_indices]
    expected /= np.linalg.norm(expected)
    assert ReplicaStabilizerRenyiEntropy().run(truncated) == pytest.approx(_pauli_entropy(expected), abs=1e-12)
    np.testing.assert_array_equal(wavefunction.get_coefficients(), coefficients)
    assert wavefunction.content_hash() == original_hash


@pytest.mark.parametrize("state", [[0.0, 0.0], [0.6, 0.7], [np.sqrt(1 + 2e-12), 0.0], [1e200, 0.0], [1e154, 1e154]])
def test_unnormalized_input_rejected(state):
    """Reject materially unnormalized states with the existing normalization error."""
    with pytest.raises(ValueError, match="must be normalized"):
        _calculate(state)


def test_roundoff_normalization_is_bounded_and_does_not_mutate(monkeypatch):
    """Correct permitted normalization drift without changing the supplied coefficients."""
    state = [np.sqrt(1 + 0.5e-12), 0.0]
    wavefunction = create_dense_wavefunction(state)
    kernel = MagicMock(wraps=sre._replica_moment)
    monkeypatch.setattr(sre, "_replica_moment", kernel)
    assert ReplicaStabilizerRenyiEntropy().run(wavefunction) == 0
    np.testing.assert_array_equal(kernel.call_args.args[1], [1.0])
    np.testing.assert_array_equal(wavefunction.get_coefficients(), state)


def test_custom_normalization_tolerance():
    """Accept bounded drift only when the caller explicitly allows it."""
    state = [np.sqrt(1 + 2e-11), 0.0]
    with pytest.raises(ValueError, match="must be normalized"):
        _calculate(state)
    assert _calculate(state, normalization_tolerance=1e-10) == 0.0


@pytest.mark.parametrize("setting", ["normalization_tolerance", "numerical_tolerance"])
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_tolerance(setting, value):
    """Reject invalid numerical settings explicitly."""
    with pytest.raises(ValueError, match=f"{setting} must be finite and non-negative"):
        _calculate([1.0, 0.0], **{setting: value})


@pytest.mark.parametrize("state", [[0.0, 0.0], [1e-200, 0.0]])
def test_zero_squared_norm_rejected_with_permissive_tolerance(state):
    """Reject zero and underflowed norms even when normalization tolerance is loose."""
    with pytest.raises(ValueError, match="positive squared norm"):
        _calculate(state, normalization_tolerance=2.0)


def test_zero_qubit_register_rejected_before_kernel(monkeypatch):
    """Preserve the removed result constructor's positive-register restriction."""
    monkeypatch.setattr(sre, "_sparse_coefficients", lambda *_args, **_kwargs: (0, [0], np.array([1.0])))
    kernel = MagicMock(side_effect=AssertionError("Zero-qubit inputs must not reach the kernel."))
    monkeypatch.setattr(sre, "_replica_moment", kernel)
    with pytest.raises(ValueError, match="num_qubits must be a positive integer"):
        _calculate([1.0, 0.0])
    kernel.assert_not_called()


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_coefficients(value):
    """Reject nonfinite amplitudes explicitly."""
    with pytest.raises(ValueError, match="must be finite"):
        _calculate([1.0, value])


def test_empty_expansion():
    """Reject an empty coefficient expansion."""
    wavefunction = Wavefunction(StateVectorContainer(np.array([]), [], ModelOrbitals(1)))
    with pytest.raises(ValueError, match="must not be empty"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)


@pytest.mark.parametrize("spin_half_first", [False, True])
def test_mixed_configuration_encodings_rejected(monkeypatch, spin_half_first):
    """Reject mixed occupation encodings in either order before entering the kernel."""
    determinants = [
        Configuration.from_bitstring("10000000"),
        Configuration.from_bitstring("01000000"),
        Configuration.from_bitstring("11010000"),
        Configuration.from_spin_half_string("0d000000"),
    ]
    if spin_half_first:
        determinants = determinants[-1:] + determinants[:-1]
    wavefunction = Wavefunction(StateVectorContainer(np.full(4, 0.5), determinants, ModelOrbitals(4)))
    kernel = MagicMock(wraps=sre._replica_moment)
    monkeypatch.setattr(sre, "_replica_moment", kernel)
    with pytest.raises(ValueError, match="All configurations must use the same occupation encoding"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)
    kernel.assert_not_called()


@pytest.mark.parametrize("spin_half", [False, True])
@pytest.mark.parametrize(("num_modes", "occupied_mode"), [(2, 2), (65, 69)])
def test_occupations_outside_register_rejected(monkeypatch, spin_half, num_modes, occupied_mode):
    """Reject lost occupations in either encoding, including registers wider than 64 modes."""
    symmetries = sym.SymmetryProduct([sym.axes.spin(1, True)])
    alpha = sym.SymmetryLabel([sym.axes.alpha()])
    beta = sym.SymmetryLabel([sym.axes.beta()])
    active = sym.SymmetryBlockedIndexSet(symmetries, {alpha: num_modes, beta: num_modes}, {alpha: [], beta: []})
    if spin_half:
        strings = [
            "0" * occupied_mode + "2",
            "u" + "0" * (occupied_mode - 1) + "d",
            "0u" + "0" * (occupied_mode - 2) + "d",
            "uu",
        ]
        determinants = [Configuration.from_spin_half_string(value.ljust(occupied_mode + 1, "0")) for value in strings]
    else:
        determinants = [
            Configuration.from_bitstring(format(label, f"0{occupied_mode + 1}b")[::-1])
            for label in (0, 1, 2, (1 << occupied_mode) | 3)
        ]
    wavefunction = Wavefunction(StateVectorContainer(np.full(4, 0.5), determinants, ModelOrbitals(active)))
    kernel = MagicMock(wraps=sre._replica_moment)
    monkeypatch.setattr(sre, "_replica_moment", kernel)
    with pytest.raises(ValueError, match="occupied modes outside the selected occupation register"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)
    kernel.assert_not_called()


def test_frozen_core_with_unoccupied_padding():
    """Keep inactive core occupations separate while accepting unoccupied active-storage padding."""
    symmetries = sym.SymmetryProduct([sym.axes.spin(1, True)])
    alpha = sym.SymmetryLabel([sym.axes.alpha()])
    beta = sym.SymmetryLabel([sym.axes.beta()])
    extents = {alpha: 4, beta: 4}
    active = sym.SymmetryBlockedIndexSet(symmetries, extents, {alpha: [1, 2], beta: [1, 2]})
    inactive = sym.SymmetryBlockedIndexSet(symmetries, extents, {alpha: [0], beta: [0]})
    determinants = [Configuration.from_spin_half_string(value.ljust(8, "0")) for value in ("20", "02", "ud", "du")]
    coefficients = np.array([np.sqrt(0.75), 0.2, -0.4, np.sqrt(0.05)])
    wavefunction = Wavefunction(StateVectorContainer(coefficients, determinants, ModelOrbitals(active, inactive)))
    active_only = Wavefunction(StateVectorContainer(coefficients, determinants, ModelOrbitals(2)))
    assert sre._sparse_coefficients(wavefunction, normalization_tolerance=1e-12)[:2] == (4, [5, 10, 9, 6])
    assert ReplicaStabilizerRenyiEntropy().run(wavefunction) == ReplicaStabilizerRenyiEntropy().run(active_only)


def test_duplicate_configurations_rejected():
    """Reject repeated computational-basis labels."""
    wavefunction = create_sparse_wavefunction(1, [0, 0], [0.6, 0.8])
    with pytest.raises(ValueError, match="duplicate configurations"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)


@pytest.mark.parametrize("imaginary", [0.5, 1e-30])
def test_genuinely_complex_coefficients_rejected(imaginary):
    """Reject nonzero imaginary amplitudes even when they are very small."""
    real = create_dense_wavefunction([1.0, 0.0])
    coefficients = np.array([1.0, imaginary * 1j])
    coefficients /= np.linalg.norm(coefficients)
    wavefunction = Wavefunction(StateVectorContainer(coefficients, real.get_active_determinants(), real.get_orbitals()))
    with pytest.raises(ValueError, match="only real coefficients"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)


def test_complex_storage_with_real_values():
    """Accept complex arrays whose imaginary components are exactly zero."""
    real = create_dense_wavefunction([0.6, -0.8])
    coefficients = np.array([0.6, -0.8], dtype=complex)
    wavefunction = Wavefunction(StateVectorContainer(coefficients, real.get_active_determinants(), real.get_orbitals()))
    assert ReplicaStabilizerRenyiEntropy().run(wavefunction) == pytest.approx(_calculate([0.6, -0.8]))


def test_amplitude_container_rejected():
    """Reject coupled-cluster-style amplitudes instead of treating them as coefficients."""
    orbitals = create_test_orbitals(2)
    reference = Wavefunction(StateVectorContainer(Configuration.from_spin_half_string("20"), orbitals, "electrons"))
    amplitudes = Wavefunction(AmplitudeContainer(orbitals, reference, AmplitudeType.CoupledCluster))
    with pytest.raises(TypeError, match="coefficient expansion"):
        ReplicaStabilizerRenyiEntropy().run(amplitudes)


def test_mps_container_rejected():
    """Identify unsupported MPS storage accurately without attempting coefficient extraction."""
    product = sym.SymmetryProduct([])
    label = sym.SymmetryLabel([])
    tensor = sym.SymmetryBlockedTensorRank3(
        [product] * 3,
        [{label: 1}, {label: 2}, {label: 1}],
        [((label, label, label), np.array([[1.0], [0.0]]))],
    )
    site = MPSSite(tensor, [label], [label], [label], [])
    wavefunction = Wavefunction(MPSContainer([site], ModelOrbitals(1)))
    assert wavefunction.get_container_type() == "mps"
    with pytest.raises(TypeError, match="requires a state_vector coefficient expansion.*'mps'"):
        ReplicaStabilizerRenyiEntropy().run(wavefunction)


def test_non_wavefunction_rejected():
    """Reject objects outside the public wavefunction input contract."""
    with pytest.raises(TypeError, match="must be a Wavefunction"):
        ReplicaStabilizerRenyiEntropy().run([1.0, 0.0])


@pytest.mark.parametrize("moment", [0.0, -0.1, np.nan, np.inf, 1.01, 2.0**-10])
def test_invalid_replica_results_raise(monkeypatch, moment):
    """Reject nonphysical moments or entropy rather than returning a plausible result."""
    monkeypatch.setattr(sre, "_replica_moment", lambda *_args: moment)
    with pytest.raises(RuntimeError, match="replica calculation produced"):
        _calculate([1.0, 0.0])


def test_bounded_moment_roundoff(monkeypatch):
    """Clip a moment exceeding one only within the existing roundoff tolerance."""
    monkeypatch.setattr(sre, "_replica_moment", lambda *_args: 1 + 0.5e-12)
    result = _calculate([1.0, 0.0])
    assert result == 0
    assert copysign(1.0, result) == 1.0


def test_bounded_entropy_roundoff(monkeypatch):
    """Clip an injected entropy just above the register-size bound."""
    monkeypatch.setattr(sre, "_replica_moment", lambda *_args: 2.0 ** -(1 + 0.5e-12))
    assert _calculate([1.0, 0.0]) == 1


@pytest.mark.parametrize("excess", [2e-12, 1e-5])
def test_entropy_above_roundoff_tolerance_raises(monkeypatch, excess):
    """Reject entropy excesses beyond tolerance, including the agreed clear-error case."""
    monkeypatch.setattr(sre, "_replica_moment", lambda *_args: 2.0 ** -(1 + excess))
    with pytest.raises(RuntimeError, match="above n"):
        _calculate([1.0, 0.0])


@pytest.mark.parametrize("moment", [1 + 2e-10, 2.0 ** -(1 + 2e-10)])
def test_custom_numerical_tolerance(monkeypatch, moment):
    """Apply the configured allowance to both moment and entropy bounds."""
    monkeypatch.setattr(sre, "_replica_moment", lambda *_args: moment)
    with pytest.raises(RuntimeError, match="replica calculation produced"):
        _calculate([1.0, 0.0])
    assert _calculate([1.0, 0.0], numerical_tolerance=1e-9) == (0.0 if moment > 1 else 1.0)


def test_h2_ground_state_against_all_paulis():
    """Compare a native H2 ground-state calculation with every Pauli expectation."""
    _, mean_field = algorithms.create("scf_solver").run(create_h2_molecule(), 0, 1, "sto-3g")
    hamiltonian = algorithms.create("hamiltonian_constructor").run(mean_field.get_orbitals())
    _, ground_state = algorithms.create("multi_configuration_calculator", "macis_cas").run(hamiltonian, 1, 1)
    state = np.zeros(16)
    for determinant, coefficient in zip(
        ground_state.get_active_determinants(), ground_state.get_coefficients(), strict=True
    ):
        index = int("".join(str(bit) for bit in reversed(determinant.to_bits(4))), 2)
        state[index] = coefficient
    result = algorithms.create("stabilizer_renyi_entropy", "replica").run(ground_state)
    n, _, _ = sre._sparse_coefficients(ground_state, normalization_tolerance=1e-12)
    assert n == 4
    assert result == pytest.approx(_pauli_entropy(state), abs=1e-10)
    assert result > 0
