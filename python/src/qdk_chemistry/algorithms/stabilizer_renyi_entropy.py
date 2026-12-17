"""Second-order stabilizer Renyi entropy from sparse, real wavefunctions."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from abc import abstractmethod
from itertools import combinations
from math import fsum, isfinite, log2, sqrt
from typing import TYPE_CHECKING

import numpy as np

from qdk_chemistry.algorithms.base import Algorithm, AlgorithmFactory
from qdk_chemistry.data import Settings, Wavefunction

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

__all__ = [
    "ReplicaStabilizerRenyiEntropy",
    "StabilizerRenyiEntropy",
    "StabilizerRenyiEntropyFactory",
    "StabilizerRenyiEntropySettings",
]

_SCALAR_CONFIGURATION_LIMIT = 16


class StabilizerRenyiEntropySettings(Settings):
    """Settings for real, second-order stabilizer Renyi entropy."""

    def __init__(self) -> None:
        """Initialize input-normalization and numerical-bound tolerances."""
        super().__init__()
        self._set_default(
            "normalization_tolerance",
            "double",
            1e-12,
            "Allowed absolute deviation of the input squared norm from one.",
        )
        self._set_default(
            "numerical_tolerance",
            "double",
            1e-12,
            "Allowed roundoff beyond the Pauli fourth-moment and entropy bounds.",
        )


class StabilizerRenyiEntropy(Algorithm):
    """Base interface for stabilizer Renyi entropy algorithms."""

    def type_name(self) -> str:
        """Return the algorithm type identifier."""
        return "stabilizer_renyi_entropy"

    @abstractmethod
    def _run_impl(self, wavefunction: Wavefunction) -> float:
        """Return stabilizer Renyi entropy in bits for an active-space wavefunction."""


def _sparse_coefficients(
    wavefunction: Wavefunction, *, normalization_tolerance: float
) -> tuple[int, list[int], "NDArray[np.float64]"]:
    """Extract real, normalized occupation coefficients without a dense vector."""
    if not isinstance(wavefunction, Wavefunction):
        raise TypeError("wavefunction must be a Wavefunction.")
    container_type = wavefunction.get_container_type()
    if container_type != "state_vector":
        raise TypeError(
            "Stabilizer Renyi entropy requires a state_vector coefficient expansion; "
            f"received container type {container_type!r}."
        )

    determinants = wavefunction.get_active_determinants()
    coefficients = np.asarray(wavefunction.get_coefficients())
    if not determinants or coefficients.size == 0:
        raise ValueError("The wavefunction coefficient expansion must not be empty.")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Wavefunction coefficients must be finite.")
    if np.iscomplexobj(coefficients) and np.any(coefficients.imag != 0):
        raise ValueError("The replica backend currently supports only real coefficients.")

    coefficients = np.asarray(coefficients.real, dtype=np.float64)
    try:
        norm_squared = fsum(float(c) * float(c) for c in coefficients)
    except OverflowError as error:
        raise ValueError("The input wavefunction must be normalized: squared-norm summation overflowed.") from error
    if not isfinite(norm_squared) or abs(norm_squared - 1.0) > normalization_tolerance:
        raise ValueError(
            "The input wavefunction must be normalized: "
            f"sum(abs(c)**2) = {norm_squared!r}, tolerance = {normalization_tolerance}."
        )
    if norm_squared <= 0:
        raise ValueError("The wavefunction must have a positive squared norm.")

    bits_per_mode = determinants[0].bits_per_mode()
    if bits_per_mode not in (1, 2):
        raise ValueError("Only binary spinless or spin-half occupation configurations are supported.")
    if any(det.bits_per_mode() != bits_per_mode for det in determinants):
        raise ValueError("All configurations must use the same occupation encoding.")
    num_qubits = wavefunction.get_configuration_set().num_modes() * bits_per_mode
    labels = [sum(int(bit) << q for q, bit in enumerate(det.to_bits(num_qubits))) for det in determinants]
    if any(label.bit_count() != det.total_occupation() for det, label in zip(determinants, labels, strict=True)):
        raise ValueError("Configurations must not contain occupied modes outside the selected occupation register.")
    if len(set(labels)) != len(labels):
        raise ValueError("The coefficient expansion must not contain duplicate configurations.")
    return num_qubits, labels, coefficients


def _scalar_replica_moment(labels: list[int], coefficients: "NDArray[np.float64]") -> float:
    """Evaluate tiny expansions without NumPy batching overhead."""
    amplitudes = dict(sorted(zip(labels, coefficients.tolist(), strict=True)))
    squared = {x: c * c for x, c in amplitudes.items()}
    fourth = [c * c for c in squared.values()]
    configurations = list(amplitudes)

    def distinct_terms() -> "Iterator[float]":
        for x, y, z, w in combinations(configurations, 4):
            partner = (
                amplitudes.get(x ^ y ^ z, 0.0)
                * amplitudes.get(x ^ y ^ w, 0.0)
                * amplitudes.get(x ^ z ^ w, 0.0)
                * amplitudes.get(y ^ z ^ w, 0.0)
            )
            yield amplitudes[x] * amplitudes[y] * amplitudes[z] * amplitudes[w] * partner

    def repeated_terms() -> "Iterator[float]":
        for i, x in enumerate(configurations):
            for y in configurations[i + 1 :]:
                for z in configurations:
                    if z not in (x, y):
                        yield squared[x] * squared[y] * squared[z] * squared.get(x ^ y ^ z, 0.0)

    # Fully ordered distinct indices have 24 permutations. The remaining factors
    # count one-pair, two-pair/triple, and all-equal replica index patterns.
    return fsum(
        (
            24.0 * fsum(distinct_terms()),
            12.0 * fsum(repeated_terms()),
            14.0 * fsum(a * b for a, b in combinations(fourth, 2)),
            fsum(c * c for c in fourth),
        )
    )


def _replica_moment(labels: list[int], coefficients: "NDArray[np.float64]") -> float:
    """Evaluate permutation-grouped replicas with quadratic index storage."""
    count = len(labels)
    if count <= _SCALAR_CONFIGURATION_LIMIT:
        return _scalar_replica_moment(labels, coefficients)

    amplitudes = sorted(zip(labels, coefficients.tolist(), strict=True))
    configurations = [x for x, _ in amplitudes]
    values = np.array([c for _, c in amplitudes] + [0.0])
    squared = values * values
    fourth = squared * squared

    # Equal pair XORs identify triple-XOR partners without a register-sized table.
    pair_ids = np.zeros((count, count), dtype=np.intp)
    xor_groups = {0: 0}
    for i, x in enumerate(configurations):
        for j in range(i + 1, count):
            group = xor_groups.setdefault(x ^ configurations[j], len(xor_groups))
            pair_ids[i, j] = pair_ids[j, i] = group
    lookup = np.full(len(xor_groups), count, dtype=np.intp)
    del xor_groups
    indices = np.arange(count)
    partners = np.full((count + 1, count + 1), count, dtype=np.intp)
    distinct_sums = []
    repeated_sums = []
    for y in range(1, count):
        # partners[i,j] indexes c[y ^ i ^ j] in configuration-label notation.
        # The sentinel count indexes zero, including further sentinel lookups.
        lookup.fill(count)
        lookup[pair_ids[y]] = indices
        partners[:count, :count] = lookup[pair_ids]

        repeated = squared[partners[:y, :count]]
        repeated[np.arange(y), np.arange(y)] = 0.0
        repeated[:, y] = 0.0
        repeated_sums.append(float(squared[y] * np.sum(repeated * squared[:y, None] * squared[None, :count])))

        z, w = np.triu_indices(count - y - 1, 1)
        z += y + 1
        w += y + 1
        q = partners[z, w]
        present = q != count
        z, w, q = z[present], w[present], q[present]
        if q.size == 0:
            continue
        common = values[z] * values[w] * values[q]
        for x in range(y):
            # x<y<z<w. For q=y^z^w, x^z^w=x^y^q.
            row_values = values[partners[x]]
            distinct_sums.append(
                float(values[x] * values[y] * np.sum(common * row_values[z] * row_values[w] * row_values[q]))
            )

    return fsum(
        (
            24.0 * fsum(distinct_sums),
            12.0 * fsum(repeated_sums),
            14.0 * fsum(a * b for a, b in combinations(fourth[:count].tolist(), 2)),
            fsum(c * c for c in fourth[:count].tolist()),
        )
    )


class ReplicaStabilizerRenyiEntropy(StabilizerRenyiEntropy):
    """Exact real 2-SRE in bits, using sparse Jordan-Wigner occupations.

    No state-preparation circuit, Pauli enumeration, tapering, or dense
    ``2**n`` allocation is used. Worst-case runtime is quartic in the retained
    number of configurations; auxiliary storage is quadratic in that number.
    """

    def __init__(self) -> None:
        """Initialize the replica backend with configurable numerical tolerances."""
        super().__init__()
        self._settings = StabilizerRenyiEntropySettings()

    def name(self) -> str:
        """Return the backend identifier."""
        return "replica"

    def _run_impl(self, wavefunction: Wavefunction) -> float:
        """Validate and return the supplied state's second-order entropy in bits.

        Only normalization drift within ``normalization_tolerance`` is corrected.
        Every nonzero coefficient is retained; any truncation is caller-side.
        """
        normalization_tolerance = self._settings.get("normalization_tolerance")
        numerical_tolerance = self._settings.get("numerical_tolerance")
        for name, value in (
            ("normalization_tolerance", normalization_tolerance),
            ("numerical_tolerance", numerical_tolerance),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        num_qubits, labels, coefficients = _sparse_coefficients(
            wavefunction, normalization_tolerance=normalization_tolerance
        )
        if num_qubits < 1:
            raise ValueError("num_qubits must be a positive integer.")
        support = coefficients != 0
        if not np.any(support):
            raise ValueError("The wavefunction must contain at least one nonzero coefficient.")
        retained_coefficients = coefficients[support]
        retained_norm = sqrt(fsum(float(c) * float(c) for c in retained_coefficients))
        retained_coefficients = retained_coefficients / retained_norm
        retained_labels = [x for x, keep in zip(labels, support, strict=True) if keep]
        moment = _replica_moment(retained_labels, retained_coefficients)
        if not isfinite(moment) or moment <= 0 or moment > 1.0 + numerical_tolerance:
            raise RuntimeError(f"The replica calculation produced an invalid Pauli fourth moment: {moment!r}.")
        entropy = 0.0 if moment >= 1.0 else -log2(moment)
        if entropy > num_qubits + numerical_tolerance:
            raise RuntimeError(f"The replica calculation produced entropy {entropy!r} above n = {num_qubits}.")
        return float(min(entropy, num_qubits))


class StabilizerRenyiEntropyFactory(AlgorithmFactory):
    """Factory for stabilizer Renyi entropy backends."""

    def algorithm_type_name(self) -> str:
        """Return the algorithm type identifier."""
        return "stabilizer_renyi_entropy"

    def default_algorithm_name(self) -> str:
        """Return the sparse replica backend as the default."""
        return "replica"
