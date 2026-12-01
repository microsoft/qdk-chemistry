"""QDK/Chemistry implementation of the qDRIFT randomized evolution builder.

This module implements the qDRIFT algorithm for Hamiltonian simulation, which provides
an alternative to deterministic Trotter decomposition by using randomized sampling.

References:
    Campbell, E. (2019). Random Compiler for Fast Hamiltonian Simulation.
    Physical Review Letters, 123(7), 070503.
    https://arxiv.org/abs/1811.08017
    https://doi.org/10.1103/PhysRevLett.123.070503

"""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from typing import ClassVar

import numpy as np

from qdk_chemistry.algorithms.hamiltonian_unitary_builder.base import (
    HamiltonianUnitaryBuilder,
    TimeEvolutionBuilder,
    TimeEvolutionSettings,
)
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution.qdrift_error import (
    _campbell_samples,
    _qdrift_lambda,
)
from qdk_chemistry.data import QubitOperator, UnitaryRepresentation
from qdk_chemistry.data.qubit_operator.containers.pauli_decomposition import PauliDecompositionContainer
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)
from qdk_chemistry.utils.pauli_commutation import (
    do_pauli_maps_qw_commute,
    get_commutation_checker,
)

__all__: list[str] = ["QDrift", "QDriftSettings"]

_AUTO_NUM_SAMPLES = -1
_DEFAULT_NUM_SAMPLES = 100


class QDriftSettings(TimeEvolutionSettings):
    """Settings for qDRIFT randomized decomposition builder.

    The qDRIFT algorithm approximates the time evolution operator using randomized
    sampling of Hamiltonian terms. The error scales as O(λ²t²/N), where λ is the
    1-norm of the Hamiltonian coefficients, t is evolution time, and N is the
    number of samples.
    """

    _reference_defaults: ClassVar[dict[str, int]] = {"num_samples": _AUTO_NUM_SAMPLES}

    def __init__(self):
        """Initialize QDriftSettings with default values.

        Attributes:
            num_samples: Number of random samples N. More samples = higher accuracy.
                         Error scales as O(λ²t²/N).
            seed: Random seed for reproducibility. Use -1 for non-deterministic behavior.
            merge_duplicate_terms: Whether to fuse identical Pauli terms that
                appear in consecutive mutually-commuting runs, reducing circuit
                depth.  Only equal operators are combined; distinct commuting
                terms are kept separate.  The merging is exact and preserves
                the error bound.

        """
        super().__init__()
        self._set_default(
            "num_samples",
            "int",
            _DEFAULT_NUM_SAMPLES,
            "Sample floor. In an AlgorithmRef, -1 selects the enclosing algorithm's floor (100 standalone). "
            "Error scales as O(λ²t²/N).",
        )
        self._set_default(
            "target_accuracy",
            "double",
            0.0,
            "Target accuracy ε for automatic sample-count computation (0.0 means disabled). "
            "Uses N >= ceil(2 λ² t² / ε).",
        )
        self._set_default(
            "error_bound",
            "string",
            "campbell",
            "Strategy for computing the qDRIFT error bound ('campbell').",
            ["campbell"],
        )
        self._set_default(
            "weight_threshold",
            "float",
            1e-12,
            "The absolute threshold for filtering small coefficients.",
        )
        self._set_default(
            "seed",
            "int",
            -1,
            "Random seed for reproducibility. Use -1 for non-deterministic.",
        )
        self._set_default(
            "merge_duplicate_terms",
            "bool",
            True,
            "Fuse identical Pauli terms within consecutive commuting runs to reduce circuit depth.",
        )
        self._set_default(
            "commutation_type",
            "string",
            "general",
            "Commutation check for merging: 'qubit_wise' (per-qubit) or 'general' (standard Pauli).",
            ["qubit_wise", "general"],
        )


class QDrift(TimeEvolutionBuilder):
    r"""qDRIFT randomized product formula builder.

    Implements the qDRIFT algorithm from Campbell (2019), which approximates the
    time evolution operator :math:`U(t) = e^{-iHt}` using randomized sampling of
    Hamiltonian terms.

    Instead of applying all Hamiltonian terms in a fixed sequence (as in Trotter
    decomposition), qDRIFT randomly samples terms with probability proportional
    to their coefficient magnitudes. This can achieve better gate complexity for
    Hamiltonians with many terms.

    The algorithm works as follows:

    1. Compute :math:`\lambda = \sum_j |h_j|` (1-norm of coefficients)
    2. Build probability distribution :math:`p_j = |h_j| / \lambda`
    3. Sample N terms according to this distribution
    4. Each sample contributes :math:`e^{-i \cdot \text{sign}(h_j) \cdot \lambda t / N \cdot P_j}`

    The approximation error is bounded by :math:`\epsilon \leq 2\lambda^2 t^2 / N`.

    Attributes:
        num_samples: Number of random samples to draw.
        seed: Random seed for reproducibility.
        merge_duplicate_terms: Whether to fuse identical Pauli terms within
            consecutive commuting runs.

    Examples:
        >>> from qdk_chemistry.algorithms import create
        >>> # Create a qDRIFT builder with 500 samples
        >>> qdrift = create("hamiltonian_unitary_builder", "qdrift", num_samples=500, seed=42, time=1.0)
        >>> # Use it to build a unitary representation for a Hamiltonian
        >>> unitary_rep = qdrift.run(qubit_hamiltonian)

    References:
        Campbell, E. (2019). Random Compiler for Fast Hamiltonian Simulation.
        Physical Review Letters, 123(7), 070503.
        https://arxiv.org/abs/1811.08017
        https://doi.org/10.1103/PhysRevLett.123.070503

    """

    def __init__(
        self,
        *,
        time: float = 0.0,
        num_samples: int = _DEFAULT_NUM_SAMPLES,
        target_accuracy: float = 0.0,
        error_bound: str = "campbell",
        weight_threshold: float = 1e-12,
        seed: int = -1,
        merge_duplicate_terms: bool = True,
        commutation_type: str = "general",
        power: int = 1,
        power_strategy: str = "repeat",
    ):
        """Initialize qDRIFT builder with specified settings.

        Args:
            time: The evolution time. Defaults to 0.0.
            num_samples: Number of random samples N. Acts as a manual floor when
                ``target_accuracy`` is also provided (the larger value wins). More
                samples increase accuracy but also increase circuit depth. Error
                scales as O(λ²t²/N). Defaults to 100.
            target_accuracy: Target accuracy ε for automatic sample-count
                computation using the Campbell (2019) bound
                ``N >= ceil(2 λ² t² / ε)``. Use ``0.0`` (default) to disable
                and rely solely on ``num_samples``. When both are provided, the
                larger of the two values is used.
            error_bound: Strategy for computing the qDRIFT error bound. Currently
                only ``"campbell"`` is supported. Defaults to ``"campbell"``.
            weight_threshold: Threshold for filtering small coefficients when
                computing λ and when sampling. Defaults to 1e-12.
            seed: Random seed for reproducibility. Use -1 for non-deterministic
                sampling. Defaults to -1.
            merge_duplicate_terms: If ``True``, identical Pauli terms within
                consecutive mutually-commuting runs are fused to reduce
                circuit depth.  Distinct commuting terms are kept separate.
                The merging is exact and preserves the Campbell (2019)
                error bound.  Defaults to ``True``.
            commutation_type: Commutation check used when merging duplicate
                terms.  ``"qubit_wise"`` requires every single-qubit
                pair to commute individually — stricter but always safe.
                ``"general"`` (default) uses standard Pauli commutation (even number of
                anti-commuting positions), which allows larger merge groups.
            power: The power to raise the unitary to. Defaults to 1.
            power_strategy: Strategy for U^power: ``"rescale"`` scales
                time, ``"repeat"`` repeats the circuit. Defaults to ``"repeat"``.

        """
        super().__init__()
        self._settings = QDriftSettings()
        self._settings.set("time", time)
        self._settings.set("power", power)
        self._settings.set("power_strategy", power_strategy)
        self._settings.set("num_samples", num_samples)
        self._settings.set("target_accuracy", target_accuracy)
        self._settings.set("error_bound", error_bound)
        self._settings.set("weight_threshold", weight_threshold)
        self._settings.set("seed", seed)
        self._settings.set("merge_duplicate_terms", merge_duplicate_terms)
        self._settings.set("commutation_type", commutation_type)

    def _run_impl(self, qubit_hamiltonian: QubitOperator) -> UnitaryRepresentation:
        r"""Construct the unitary representation using qDRIFT randomized sampling.

        The qDRIFT method approximates :math:`e^{-iHt}` by:

        1. Computing :math:`\lambda = \sum_j |h_j|`
        2. Sampling N term indices with probability :math:`p_j = |h_j|/\lambda`
        3. For each sampled term j, applying :math:`e^{-i \cdot \text{sign}(h_j) \cdot \lambda t / N \cdot P_j}`

        Args:
            qubit_hamiltonian: The qubit Hamiltonian to be used in the construction.

        Returns:
            UnitaryRepresentation: The unitary representation built by qDRIFT sampling.

        """
        if not isinstance(qubit_hamiltonian, QubitOperator):
            raise TypeError(
                f"The {self.name()!r} builder takes a QubitOperator, got {type(qubit_hamiltonian).__name__}."
            )
        effective_time, power_repetitions = self._resolve_power()
        time: float = effective_time
        seed: int = self._settings.get("seed")
        rng = np.random.default_rng(seed if seed >= 0 else None)
        weight_threshold: float = self._settings.get("weight_threshold")

        container_type = qubit_hamiltonian.get_container_type()
        if not isinstance(qubit_hamiltonian.get_container(), PauliDecompositionContainer):
            raise ValueError(
                f"qDRIFT time evolution requires a Pauli decomposition qubit operator; "
                f"got the {container_type!r} representation."
            )

        if not qubit_hamiltonian.is_hermitian(tolerance=weight_threshold):
            raise ValueError("Non-Hermitian Hamiltonian: coefficients have nonzero imaginary parts.")

        # Build (label, real_coeff) pairs from the Hamiltonian, dropping
        # sub-threshold terms so λ and the sampling distribution match.
        all_terms = [
            (label, coeff) for label, coeff in qubit_hamiltonian.get_real_coefficients(tolerance=weight_threshold)
        ]

        num_samples = self._resolve_num_samples(qubit_hamiltonian, time)

        terms = self._sample_qdrift_terms(all_terms, time, num_samples, rng)

        # Optionally fuse identical Pauli operators that appear within
        # consecutive mutually-commuting runs.  Within such a run,
        # identical Pauli strings satisfy e^{-iaP} e^{-ibP} = e^{-i(a+b)P}
        # exactly, reducing circuit depth.  Distinct Pauli strings are
        # kept as separate rotations and non-commuting boundaries are
        # never crossed, preserving the Campbell (2019) error bound.
        if self._settings.get("merge_duplicate_terms"):
            commute_fn = get_commutation_checker(self._settings.get("commutation_type"))
            terms = self._merge_duplicate_terms(terms, commute_fn=commute_fn)

        return UnitaryRepresentation(
            container=PauliProductFormulaContainer(
                step_terms=terms,
                step_reps=power_repetitions,
                num_qubits=qubit_hamiltonian.num_qubits,
                scale=time * power_repetitions,
            )
        )

    # ------------------------------------------------------------------
    # qDRIFT sampling and duplicate-term fusion helpers
    # ------------------------------------------------------------------

    def _resolve_num_samples(self, qubit_hamiltonian: QubitOperator, time: float) -> int:
        """Determine the number of qDRIFT samples to use.

        When both *num_samples* and *target_accuracy* are provided, the
        larger value wins. When neither is provided, the default
        *num_samples* is used.
        """
        lambda_norm = 0.0
        if self._settings.get("target_accuracy") > 0.0:
            lambda_norm = _qdrift_lambda(qubit_hamiltonian, self._settings.get("weight_threshold"))
        return self._resolve_num_samples_from_lambda(lambda_norm, time)

    def _resolve_num_samples_from_lambda(
        self, lambda_norm: float, time: float, minimum_samples: int | None = None
    ) -> int:
        """Size samples from a precomputed sampled-term norm, optionally replacing the configured floor."""
        num_samples = self._settings.get("num_samples") if minimum_samples is None else minimum_samples
        if num_samples == _AUTO_NUM_SAMPLES:
            num_samples = _DEFAULT_NUM_SAMPLES
        if num_samples <= 0:
            raise ValueError(f"num_samples must be a positive integer, got {num_samples}.")

        target_accuracy = self._settings.get("target_accuracy")
        if target_accuracy <= 0.0:
            return num_samples

        error_bound = self._settings.get("error_bound")
        if error_bound != "campbell":
            raise NotImplementedError(f"Unsupported qDRIFT error_bound: {error_bound!r}.")

        return max(num_samples, _campbell_samples(lambda_norm, time, target_accuracy))

    @staticmethod
    def _sample_qdrift_terms(
        terms: list[tuple[str, float]],
        time: float,
        num_samples: int,
        rng: np.random.Generator,
    ) -> list[ExponentiatedPauliTerm]:
        """Build qDRIFT-style random samples from a set of Pauli terms.

        Each term ``(label, coeff)`` is sampled with probability proportional
        to ``|coeff|``.  Every sample contributes a rotation
        ``exp(-i * sign(coeff) * λ * t / N * P)`` where ``λ`` is the 1-norm
        of the coefficients and ``N`` is the number of samples.

        Args:
            terms: List of ``(pauli_label, coefficient)`` pairs.
            time: Evolution time for this block.
            num_samples: Number of random samples (N).
            rng: Random number generator.

        Returns:
            List of :class:`ExponentiatedPauliTerm` for the sampled sequence.

        """
        if len(terms) == 0:
            return []

        if num_samples <= 0:
            raise ValueError(f"num_samples must be a positive integer, got {num_samples}.")

        coeffs = np.array([c for _, c in terms])
        abs_coeffs = np.abs(coeffs)
        lambda_norm = float(abs_coeffs.sum())

        if lambda_norm < 1e-14:
            return []

        probabilities = abs_coeffs / lambda_norm
        term_indices = rng.choice(len(terms), size=num_samples, p=probabilities)

        angle_magnitude = lambda_norm * time / num_samples

        result: list[ExponentiatedPauliTerm] = []
        for idx in term_indices:
            label, coeff = terms[idx]
            sign = 1.0 if coeff >= 0 else -1.0
            mapping = HamiltonianUnitaryBuilder._pauli_label_to_map(label)  # noqa: SLF001
            result.append(ExponentiatedPauliTerm(pauli_term=mapping, angle=sign * angle_magnitude))

        return result

    @classmethod
    def _merge_duplicate_terms(
        cls,
        terms: list[ExponentiatedPauliTerm],
        commute_fn=None,
    ) -> list[ExponentiatedPauliTerm]:
        r"""Fuse identical Pauli operators within consecutive commuting runs.

        Walks through the term sequence and accumulates maximal runs of
        mutually commuting terms (using the supplied commutation checker).
        Within each run, *identical* Pauli operators (same string) have
        their rotation angles summed:

        .. math::

            e^{-i a P}\,e^{-i b P} = e^{-i(a+b)P}

        This is exact because scalar multiples of the same operator
        trivially commute.  Distinct Pauli strings are **not** combined;
        they remain as separate rotations.  Non-commuting boundaries are
        never crossed.

        Args:
            terms: Ordered list of exponentiated Pauli terms.
            commute_fn: A callable ``(a, b) -> bool`` that checks whether
                two Pauli term mappings commute.  Defaults to
                :func:`~qdk_chemistry.utils.pauli_commutation.do_pauli_maps_qw_commute` if ``None``.

        Returns:
            A (potentially shorter) list producing the same unitary.

        """
        if not terms:
            return terms

        if commute_fn is None:
            commute_fn = do_pauli_maps_qw_commute

        result: list[ExponentiatedPauliTerm] = []
        group: list[ExponentiatedPauliTerm] = [terms[0]]

        for term in terms[1:]:
            if all(commute_fn(term.pauli_term, g.pauli_term) for g in group):
                group.append(term)
            else:
                result.extend(cls._flush_duplicate_terms(group))
                group = [term]

        result.extend(cls._flush_duplicate_terms(group))
        return result

    @staticmethod
    def _flush_duplicate_terms(
        group: list[ExponentiatedPauliTerm],
    ) -> list[ExponentiatedPauliTerm]:
        """Fuse *identical* Pauli operators within a mutually qubit-wise commuting group.

        Only rotations around the **same** Pauli string have their angles
        summed (e^{-iaP} e^{-ibP} = e^{-i(a+b)P}).  Distinct Pauli
        strings are emitted as separate terms.  Terms whose fused angle
        is exactly zero are dropped.

        """
        merged: dict[tuple[tuple[int, str], ...], float] = {}
        for term in group:
            key = tuple(sorted(term.pauli_term.items()))
            merged[key] = merged.get(key, 0.0) + term.angle

        return [
            ExponentiatedPauliTerm(pauli_term=dict(key), angle=angle) for key, angle in merged.items() if angle != 0.0
        ]

    def name(self) -> str:
        """Return the name of the unitary builder."""
        return "qdrift"

    def type_name(self) -> str:
        """Return hamiltonian_unitary_builder as the algorithm type name."""
        return "hamiltonian_unitary_builder"
