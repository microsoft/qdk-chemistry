"""Integration tests for phase estimation with the SOSSA block encoding.

Tests the full pipeline:
    DFTHCHamiltonianContainer → SOSSABuilder → UnitaryRepresentation
    → SOSSAMapper → Circuit → unary-iteration QPE → energy

and standard QPE through ControlledSOSSAMapper, which iterative QPE rejects.
"""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import json
import math
from contextvars import copy_context
from pathlib import Path

import numpy as np
import pytest

from qdk_chemistry.algorithms import available, create
from qdk_chemistry.algorithms.amplitude_amplification.qpe_subspace import QPESubspaceMarking
from qdk_chemistry.algorithms.circuit_mapper.sossa_mapper import SOSSAMapper
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.block_encoding.sossa import SOSSABuilder
from qdk_chemistry.algorithms.phase_estimation.standard_phase_estimation import StandardPhaseEstimation
from qdk_chemistry.algorithms.phase_estimation.unary_phase_estimation import UnaryPhaseEstimation
from qdk_chemistry.algorithms.state_preparation.qrom_state_prep import QROMStatePreparation
from qdk_chemistry.data import (
    AlgorithmRef,
    Circuit,
    Configuration,
    DFTHCHamiltonianContainer,
    Hamiltonian,
    MajoranaMapping,
    StateVectorContainer,
    Wavefunction,
)
from qdk_chemistry.data.circuit import QsharpFactoryData
from qdk_chemistry.utils.qsharp import QSHARP_UTILS, get_qsharp_context, use_qsharp_context

from .helpers import (
    create_random_factorized_hamiltonian,
    create_sparse_wavefunction,
    create_test_orbitals,
    factorized_hamiltonian_to_sossa_operator,
    native_trace,
    unary_qpe_window_distance,
)
from .reference_tolerances import ci_energy_tolerance

# ═══════════════════════════════════════════════════════════════════════════════
# Test Hamiltonian construction (small DFTHC-like H2 data)
# ═══════════════════════════════════════════════════════════════════════════════


#: The factorized H2 shipped with the examples, which the SOSSA notebook also loads.
H2_DFTHC_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "data" / "h2_dfthc_r2_b2_c1.hamiltonian.json"


def _build_h2_dfthc_data():
    """Load the shipped factorized H2 and return its tensors.

    Returns a dict with all tensor data needed for SOSSA.
    """
    container = json.loads(H2_DFTHC_EXAMPLE.read_text())["container"]
    n_orb = int(container["orbitals"]["num_orbitals"])
    n_ranks = int(container["num_ranks"])
    n_bases = int(container["num_bases"])
    n_copies = int(container["num_copies"])

    return {
        "h1": np.asarray(container["one_body_integrals"], dtype=float).reshape(n_orb, n_orb),
        # u_matrices is [R, B, N] and w_matrices [R, B, C], both stored flat.
        "basis_vectors": np.asarray(container["u_matrices"], dtype=float).reshape(n_ranks, n_bases, n_orb),
        "two_body_weights": np.asarray(container["w_matrices"], dtype=float).reshape(n_ranks, n_bases, n_copies),
        "identity_weight": np.asarray(container["wb_matrix"], dtype=float).reshape(n_ranks, n_copies),
        "core_energy": float(container["core_energy"]),
        "N": n_orb,
        "R": n_ranks,
        "B": n_bases,
        "C": n_copies,
    }


def _jordan_wigner_excitations(num_orbitals):
    r"""Build the spin-summed excitation operators ``E_pq`` in the JW encoding.

    Returns a callable ``E(p, q)`` producing the dense matrix of
    :math:`E_{pq} = \sum_\sigma a^\dagger_{p\\sigma} a_{q\\sigma}` on
    ``2 * num_orbitals`` qubits, where ``|1>`` denotes an occupied spin orbital.
    """
    num_spin_orbitals = 2 * num_orbitals
    dim = 2**num_spin_orbitals
    eye2 = np.eye(2, dtype=complex)
    pauli_z = np.diag([1.0, -1.0]).astype(complex)
    sp = np.array([[0, 0], [1, 0]], dtype=complex)  # a† = |1><0|

    def adag(i):
        ops = [pauli_z if j < i else (sp if j == i else eye2) for j in range(num_spin_orbitals)]
        result = ops[0]
        for op in ops[1:]:
            result = np.kron(result, op)
        return result

    cache = {}

    def excitation_pq(p, q):
        if (p, q) not in cache:
            mat = np.zeros((dim, dim), dtype=complex)
            for sigma in range(2):
                mat += adag(2 * p + sigma) @ adag(2 * q + sigma).conj().T
            cache[(p, q)] = mat
        return cache[(p, q)]

    return excitation_pq


def _one_body_operator(matrix, excitation_pq, dim):
    """Return ``sum_pq matrix[p, q] E_pq`` as a dense matrix."""
    out = np.zeros((dim, dim), dtype=complex)
    num_orbitals = matrix.shape[0]
    for p in range(num_orbitals):
        for q in range(num_orbitals):
            if abs(matrix[p, q]) > 1e-15:
                out += matrix[p, q] * excitation_pq(p, q)
    return out


def _dfthc_m_matrices(basis_vectors, two_body_weights):
    """Return ``M^{rc}_{pq} = sum_b w_b^{rc} u^r_{bp} u^r_{bq}`` keyed by ``(r, c)``."""
    n_ranks, b_dim, _ = basis_vectors.shape
    n_copies = two_body_weights.shape[2]
    return {
        (r, c): sum(
            two_body_weights[r, b, c] * np.outer(basis_vectors[r, b], basis_vectors[r, b]) for b in range(b_dim)
        )
        for r in range(n_ranks)
        for c in range(n_copies)
    }


def _h1_majorana(h1, basis_vectors, two_body_weights, identity_weight):
    """Replicate ``DFTHCHamiltonianContainer::get_h1_prime`` (Eq. 36).

    The SOS generators are built from the *normal-ordering corrected* one-body
    matrix, not from the bare ``h1``::

        h1' = h1 + sum_rc [ -1/2 M_rc^2 + tr(M_rc) M_rc - wB^{rc} M_rc ]
    """
    m_matrices = _dfthc_m_matrices(basis_vectors, two_body_weights)
    h1p = np.array(h1, dtype=float, copy=True)
    for (r, c), m_rc in m_matrices.items():
        h1p -= 0.5 * (m_rc @ m_rc)
        h1p += np.trace(m_rc) * m_rc
        h1p -= identity_weight[r, c] * m_rc
    return h1p


def _sos_energy_shift(h1, basis_vectors, two_body_weights, identity_weight):
    """Replicate ``SumOfSquaresQubitMapper`` ``energy_shift`` (Eq. 30), with zero core/BLISS.

    ``E_SOS = -2 sum_r w_-^{(r)} - 1/2 sum_rc |W^{(rc)}|^2``.
    """
    eigenvalues = np.linalg.eigvalsh(_h1_majorana(h1, basis_vectors, two_body_weights, identity_weight))
    negative_sum = float(-np.sum(eigenvalues[eigenvalues < 0.0]))
    w0 = identity_weight - two_body_weights.sum(axis=1)
    return -2.0 * negative_sum - 0.5 * float(np.sum(w0**2))


def _build_dfthc_hamiltonian_matrix(h1, basis_vectors, two_body_weights, identity_weight):
    """Build the SOSSA gap Hamiltonian ``H_gap = sum_G G† G`` via Jordan-Wigner."""
    num_orbitals = h1.shape[0]
    n_ranks, b_dim, _ = basis_vectors.shape
    _, n_copies = identity_weight.shape
    dim = 2 ** (2 * num_orbitals)

    excitation_pq = _jordan_wigner_excitations(num_orbitals)
    h1p = _h1_majorana(h1, basis_vectors, two_body_weights, identity_weight)
    eigvals, eigvecs = np.linalg.eigh(h1p)

    # 1) D1/Q1 generator squares.
    h_1b = np.zeros((dim, dim), dtype=complex)
    for k in range(num_orbitals):
        n_k_op = _one_body_operator(np.outer(eigvecs[:, k], eigvecs[:, k]), excitation_pq, dim)
        w_k = eigvals[k]
        if w_k > 0:
            h_1b += w_k * n_k_op
        else:
            h_1b += abs(w_k) * (2.0 * np.eye(dim) - n_k_op)

    # 2) SF squares: ½ Σ_{r,c} (W·I + Σ_b w_b L_b)²
    h_2b = np.zeros((dim, dim), dtype=complex)
    for r in range(n_ranks):
        for c_idx in range(n_copies):
            w_rc = identity_weight[r, c_idx] - np.sum(two_body_weights[r, :, c_idx])
            m_op = w_rc * np.eye(dim, dtype=complex)
            for b in range(b_dim):
                l_b = _one_body_operator(np.outer(basis_vectors[r, b], basis_vectors[r, b]), excitation_pq, dim)
                m_op += two_body_weights[r, b, c_idx] * l_b
            h_2b += 0.5 * (m_op @ m_op)

    return (h_1b + h_2b).real


def _build_physical_hamiltonian_matrix(h1, basis_vectors, two_body_weights):
    """Build the physical DFTHC electronic Hamiltonian, independently of the SOS form.

    ``H = sum_pq h1_pq E_pq + 1/2 sum_pqrs h2_pqrs (E_pq E_rs - delta_qr E_ps)``
    with the tensor-hypercontracted integrals
    ``h2_pqrs = sum_rc M^{rc}_pq M^{rc}_rs``.

    The ``- delta_qr E_ps`` term is the normal-ordering correction, which
    contracts to ``-1/2 sum_rc (M_rc @ M_rc)`` on the one-body matrix.
    """
    num_orbitals = h1.shape[0]
    dim = 2 ** (2 * num_orbitals)
    excitation_pq = _jordan_wigner_excitations(num_orbitals)

    hamiltonian = _one_body_operator(np.asarray(h1, dtype=float), excitation_pq, dim)
    for m_rc in _dfthc_m_matrices(basis_vectors, two_body_weights).values():
        m_op = _one_body_operator(m_rc, excitation_pq, dim)
        hamiltonian += 0.5 * (m_op @ m_op)
        hamiltonian -= 0.5 * _one_body_operator(m_rc @ m_rc, excitation_pq, dim)
    return hamiltonian.real


def _get_ground_state_and_energy(h_matrix, num_orbitals, nalpha=1, nbeta=1):
    """Diagonalize H_gap and return ground state within the correct particle sector.

    Returns:
        (ground_energy, ground_state_vector) in the Q# spin-blocked basis ordering.

    """
    dim = h_matrix.shape[0]

    # Build number operator
    n_hat = np.diag([bin(x).count("1") for x in range(dim)]).astype(float)

    eigenvalues, eigenvectors = np.linalg.eigh(h_matrix)

    # Filter to correct particle number sector
    target_n = nalpha + nbeta
    sector_indices = [
        i for i in range(len(eigenvalues)) if round(eigenvectors[:, i] @ n_hat @ eigenvectors[:, i]) == target_n
    ]

    if not sector_indices:
        # Fall back to full spectrum if no particle sector matches
        sector_indices = list(range(len(eigenvalues)))

    # Permute from Python Kron convention to Q# convention
    gs_idx = sector_indices[0]
    gs_energy = eigenvalues[gs_idx]
    return gs_energy, _to_qsharp_ordering(eigenvectors[:, gs_idx], num_orbitals)


def _to_qsharp_ordering(state_vector, num_orbitals):
    """Reorder a Python-Kron state vector into Q# order, with fermionic signs."""
    perm = _python_to_qsharp_permutation(num_orbitals)
    signs = _python_to_qsharp_sign(num_orbitals)
    reordered = np.zeros(len(state_vector))
    for i in range(len(state_vector)):
        reordered[perm[i]] = signs[i] * state_vector[i]
    return reordered


def _python_to_qsharp_permutation(num_orbitals):
    """Compute basis index permutation from Python Kron to Q# convention."""
    n_qubits = 2 * num_orbitals
    dim = 2**n_qubits
    perm = np.zeros(dim, dtype=int)
    for i in range(dim):
        k = 0
        for b in range(n_qubits):
            if (i >> b) & 1:
                j = n_qubits - 1 - b
                p, sigma = j // 2, j % 2
                qs_qubit = sigma * num_orbitals + p
                k |= 1 << qs_qubit
        perm[i] = k
    return perm


def _python_to_qsharp_sign(num_orbitals):
    """Fermionic sign of the mode reordering ``_python_to_qsharp_permutation`` performs.

    That permutation moves the interleaved ``(p, sigma)`` modes into spin-blocked order.
    Reordering fermionic modes reorders the creation operators of a determinant, so each
    basis state also picks up the parity of the permutation restricted to its occupied
    modes -- which relabelling the index on its own does not carry. Omitting it leaves a
    diagonal similarity transform between the two conventions: spectra agree, individual
    eigenvectors and matrix elements do not.
    """
    n_qubits = 2 * num_orbitals
    signs = np.ones(2**n_qubits)
    for i in range(2**n_qubits):
        modes = sorted(n_qubits - 1 - b for b in range(n_qubits) if (i >> b) & 1)
        images = [(j % 2) * num_orbitals + j // 2 for j in modes]
        signs[i] = (-1.0) ** sum(
            1 for a in range(len(images)) for b in range(a + 1, len(images)) if images[a] > images[b]
        )
    return signs


# ═══════════════════════════════════════════════════════════════════════════════
# SOSSA QPE helper
# ═══════════════════════════════════════════════════════════════════════════════


def _direct_state_prep(state_vector):
    """Prepare a dense real state vector given in Q# order."""
    num_system_qubits = len(state_vector).bit_length() - 1
    state_prep_params = {
        "rowMap": list(range(num_system_qubits - 1, -1, -1)),
        "stateVector": np.asarray(state_vector, dtype=float).tolist(),
        "expansionOps": [],
        "numQubits": num_system_qubits,
    }
    return Circuit(
        qsharp_factory=QsharpFactoryData(
            program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit,
            parameter=state_prep_params,
        ),
        qsharp_op=QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params),
    )


def _sossa_circuit_mapper_ref(
    *,
    outer_prepare_algorithm: str = "dense_pure_state",
    inner_prepare_algorithm: str = "direct",
    select_algorithm: str = "direct",
    coefficient_bit_precision: int = 10,
    rotation_bit_precision: int = 10,
    **settings,
) -> AlgorithmRef:
    """Return an AlgorithmRef for the SOSSA circuit mapper.

    Extra keyword settings pass through so callers can vary one mapper knob at a time.
    """
    return AlgorithmRef(
        "circuit_mapper",
        "sossa",
        outer_prepare_algorithm=AlgorithmRef("state_prep", outer_prepare_algorithm),
        inner_prepare_algorithm=inner_prepare_algorithm,
        select_algorithm=select_algorithm,
        coefficient_bit_precision=coefficient_bit_precision,
        rotation_bit_precision=rotation_bit_precision,
        **settings,
    )


def _energy_to_qpe_phase(energy_gap, lambda_sos):
    r"""Convert energy gap to QPE phase for the SOS walk operator.

    For SOS walk: cos(2πφ) = E_gap / Λ - 1

    Args:
        energy_gap: Energy measured from the SOS shift, expected in :math:`[0, 2\Lambda]`.
        lambda_sos: The block encoding normalization :math:`\Lambda`.

    Returns:
        The corresponding phase fraction in :math:`[0, 1/2]`.

    Raises:
        ValueError: If the energy falls outside the band the walk can represent. The
            previous unconditional clamp silently mapped a NaN to phase 0 and pulled an
            out-of-band spectrum back to an edge, so a block encoding with the wrong
            normalization still produced a plausible-looking phase.

    """
    cos_val = energy_gap / lambda_sos - 1.0
    if not -1.0 - 1e-9 <= cos_val <= 1.0 + 1e-9:
        raise ValueError(
            f"Energy gap {energy_gap!r} is outside the SOSSA walk band [0, {2 * lambda_sos!r}]: "
            f"cos(2*pi*phi) would have to be {cos_val!r}."
        )
    return math.acos(max(-1.0, min(1.0, cos_val))) / (2 * math.pi)


def _run_sossa_unary_qpe(num_queries, mapper_kwargs=None, shots=100, seed=20250815):
    """Run unary-iteration QPE on the H2 data and assert the measured bins are the cosine window's prediction.

    The ``num_queries + 1`` reflection slots fill ``2^n`` bins, padded unless ``num_queries``
    is one less than a power of two, and a bin is worth ``1 / 2^n``.

    The schedule applies ``W^(num_queries - 2t)``, so the register encodes *twice* the walk
    phase; ``QpeResult.phase_fraction`` is that doubled phase, folded into ``[0, 1/2]`` by
    the branch resolution in ``_post_process_phase_estimation``. The exact eigenvalue is
    folded the same way before comparing, which puts both on one scale and pins the
    schedule, the inverse QFT and the bitstring decoding together.

    Args:
        num_queries: Number of walk blocks the schedule applies.
        mapper_kwargs: Overrides for :func:`_sossa_circuit_mapper_ref`.
        shots: Number of shots to sample.
        seed: Simulator seed, fixed so the measured bins are reproducible.

    Returns:
        The QPE result, the exact ground-state energy of the gap Hamiltonian, the exact
        physical ground-state energy, and the SOSSA walk container, so a caller can also
        assert on the decoded energy.

    """
    num_bins = 1 << num_queries.bit_length()

    data = _build_h2_dfthc_data()
    n_orb = data["N"]

    h_matrix = _build_dfthc_hamiltonian_matrix(
        data["h1"],
        data["basis_vectors"],
        data["two_body_weights"],
        data["identity_weight"],
    )
    gs_energy, gs_vec = _get_ground_state_and_energy(h_matrix, n_orb, nalpha=1, nbeta=1)

    # The same state measured against the physical Hamiltonian, built straight from h1 and
    # the DFTHC factors. It never references the SOS identity weight, so it is an oracle
    # for the decoded energy that is independent of the container's ``energy_shift`` --
    # unlike ``gs_energy``, which is the quantity ``energy_shift`` is defined to offset.
    physical_energy, _ = _get_ground_state_and_energy(
        _build_physical_hamiltonian_matrix(data["h1"], data["basis_vectors"], data["two_body_weights"]),
        n_orb,
        nalpha=1,
        nbeta=1,
    )

    fh = DFTHCHamiltonianContainer(
        one_body_integrals=data["h1"],
        u_matrices=data["basis_vectors"].flatten(),
        w_matrices=data["two_body_weights"].flatten(),
        wb_matrix=data["identity_weight"],
        orbitals=create_test_orbitals(n_orb),
        core_energy=0.0,
        inactive_fock_matrix=np.zeros((n_orb, n_orb)),
    )
    sossa_op = factorized_hamiltonian_to_sossa_operator(fh)
    container = SOSSABuilder().run(sossa_op).get_container()
    state_prep = _direct_state_prep(gs_vec.real)

    qpe = UnaryPhaseEstimation(shots=shots)
    qpe.settings().set(
        "qpe_circuit_builder",
        AlgorithmRef(
            "qpe_circuit_builder",
            "qdk_unary",
            num_queries=num_queries,
            circuit_mapper=_sossa_circuit_mapper_ref(**(mapper_kwargs or {})),
            unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
        ),
    )
    qpe.settings().set(
        "circuit_executor",
        AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator", seed=seed),
    )
    result = qpe.run(qubit_hamiltonian=sossa_op, state_preparation=state_prep)

    exact_phase = _energy_to_qpe_phase(gs_energy, container.normalization)
    exact_doubled_phase = 2.0 * min(exact_phase, 0.5 - exact_phase)
    bin_error = abs(result.phase_fraction - exact_doubled_phase) * num_bins
    assert bin_error <= 1.0, (
        f"Measured 2*phi={result.phase_fraction:.6f} is {bin_error:.2f} bins away from the "
        f"exact {exact_doubled_phase:.6f} (num_bins={num_bins})."
    )
    distance = unary_qpe_window_distance(result.bitstring_counts, num_queries, exact_doubled_phase)
    assert distance < 2.5 / math.sqrt(shots), f"Measured bins are {distance:.3f} in total variation from the window."
    return result, gs_energy, physical_energy, container


#: Phase-gradient width that holds every rotation of :func:`_exact_walk_phase_problem` exactly.
_EXACT_PHASE_ROTATION_BITS = 4


def _exact_walk_phase_problem(walk_phase, prepare_consumes_gradient):
    """Build a two-orbital SOSSA problem and a state prep for its eigenstate at an exact ``walk_phase``."""
    lambda_sos, a, w1, w2 = 1.69, -1.0, 0.5, 0.3
    # Lambda does not depend on b, so b alone moves the bonding pair's energy 2(a + b) + w1^2 to walk_phase.
    b = 0.5 * (lambda_sos * (math.cos(2.0 * math.pi * walk_phase) - 1.0) - w1**2) - a
    s = 1.0 / math.sqrt(2.0)
    h1 = np.array([[a, b], [b, a]])
    basis_vectors = np.array([[[s, s], [s, -s]]])
    two_body_weights = np.array([[[w1], [w2]]])
    identity_weight = np.zeros((1, 1))
    n_orb = 2

    fh = DFTHCHamiltonianContainer(
        one_body_integrals=h1,
        u_matrices=basis_vectors.flatten(),
        w_matrices=two_body_weights.flatten(),
        wb_matrix=identity_weight,
        orbitals=create_test_orbitals(n_orb),
        core_energy=0.0,
        inactive_fock_matrix=np.zeros((n_orb, n_orb)),
    )
    operator = factorized_hamiltonian_to_sossa_operator(fh)
    container = SOSSABuilder().run(operator).get_container()
    assert container.normalization == pytest.approx(lambda_sos)
    for angles in (container.select.one_body_rotation_angles, container.select.two_body_rotation_angles):
        steps = np.asarray(angles) / (math.pi / 4.0)
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-12)

    gap_energies, gap_states = np.linalg.eigh(
        _build_dfthc_hamiltonian_matrix(h1, basis_vectors, two_body_weights, identity_weight)
    )
    distances = np.abs(gap_energies - container.normalization * (1.0 + math.cos(2.0 * math.pi * walk_phase)))
    index = int(np.argmin(distances))
    assert distances[index] < 1e-9, "no eigenstate at the target walk phase"
    assert np.partition(distances, 1)[1] > 0.1, "the target eigenstate must be non-degenerate"
    assert _energy_to_qpe_phase(gap_energies[index], container.normalization) == pytest.approx(walk_phase)

    eigenstate = gap_states[:, index]
    state = _to_qsharp_ordering(eigenstate, n_orb)
    if prepare_consumes_gradient:
        support = np.flatnonzero(np.abs(state) > 1e-12)
        wavefunction = create_sparse_wavefunction(2 * n_orb, support.tolist(), state[support].tolist())
        state_prep = QROMStatePreparation(
            rotation_bit_precision=_EXACT_PHASE_ROTATION_BITS, allocate_phase_gradient=False
        ).run(wavefunction)
        assert state_prep.metadata.num_phase_gradient_ancillas == _EXACT_PHASE_ROTATION_BITS
    else:
        state_prep = _direct_state_prep(state)

    physical = _build_physical_hamiltonian_matrix(h1, basis_vectors, two_body_weights)
    return {
        "operator": operator,
        "state_prep": state_prep,
        "energy": float(eigenstate @ physical @ eigenstate),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestSOSSAQPEIntegration:
    """Integration tests for SOSSA QPE using the full builder → mapper → unary QPE pipeline."""

    def test_sos_decomposition_reproduces_physical_hamiltonian(self):
        """H_gap + E_SOS must equal the physical Hamiltonian, eigenvalue by eigenvalue.

        This is the correctness statement that makes SOSSA a chemistry
        algorithm rather than a spectral trick: the sum-of-squares generators
        are constructed so that

            H_physical = Σ_G G†G + E_SOS · I

        with the energy shift of :cite:`Low2025` Eq. 30,
        ``E_SOS = -2 Σ_r w_-^{(r)} - ½ Σ_rc |W^{(rc)}|²``, evaluated on the
        Majorana-corrected one-body matrix of Eq. 36.  Recovering the physical
        energy from a phase estimate therefore requires adding ``E_SOS`` back.

        The whole spectrum is compared (not just the ground state) so that a
        wrong particle/hole convention or a missing normal-ordering correction
        cannot hide behind an accidental agreement at the band edge.

        The ground state is then cross-checked against a CASCI solve of the
        *container's own* integrals.  ``macis_cas`` reaches the factorized
        container through ``get_two_body_integrals``, which reconstructs
        ``h2_pqrs = sum_rc s_r M^rc_pq M^rc_rs`` in C++.  That closes the loop on
        the NumPy oracle: a convention error shared by
        ``_build_dfthc_hamiltonian_matrix`` and
        ``_build_physical_hamiltonian_matrix`` cancels in the spectrum
        comparison above, but not against the shipped reconstruction.
        """
        data = _build_h2_dfthc_data()
        n_orb = data["N"]
        h_gap = _build_dfthc_hamiltonian_matrix(
            data["h1"],
            data["basis_vectors"],
            data["two_body_weights"],
            data["identity_weight"],
        )
        h_physical = _build_physical_hamiltonian_matrix(
            data["h1"],
            data["basis_vectors"],
            data["two_body_weights"],
        )
        energy_shift = _sos_energy_shift(
            data["h1"],
            data["basis_vectors"],
            data["two_body_weights"],
            data["identity_weight"],
        )

        np.testing.assert_allclose(
            np.linalg.eigvalsh(h_gap) + energy_shift,
            np.linalg.eigvalsh(h_physical),
            rtol=0.0,
            atol=1e-10,
        )

        fh = DFTHCHamiltonianContainer(
            one_body_integrals=data["h1"],
            u_matrices=data["basis_vectors"].flatten(),
            w_matrices=data["two_body_weights"].flatten(),
            wb_matrix=data["identity_weight"],
            orbitals=create_test_orbitals(n_orb),
            core_energy=0.0,
            inactive_fock_matrix=np.zeros((n_orb, n_orb)),
        )
        # ``Hamiltonian`` takes ownership of the C++ container, so read the scalar
        # offset off ``fh`` first: ``macis_cas`` returns an energy that includes it.
        core_energy = fh.get_core_energy()
        casci_energy, _ = create("multi_configuration_calculator", "macis_cas").run(Hamiltonian(fh), 1, 1)

        gap_energy, _ = _get_ground_state_and_energy(h_gap, n_orb, nalpha=1, nbeta=1)
        assert gap_energy + energy_shift == pytest.approx(casci_energy - core_energy, abs=ci_energy_tolerance)

    def test_ground_state_energy_recovered_from_walk_eigenphase(self):
        """Decoding a walk eigenphase must return the exact physical ground energy.

        Exercises the full decoding chain the QPE driver uses: the walk
        eigenvalue associated with gap energy ``E_gap`` is ``e^{±2πiφ}`` with
        ``E_gap = Λ(1 + cos 2πφ)`` (:cite:`Low2025`, Eq. 11), and
        ``SOSSABlockEncodingContainer.eigenvalue_from_phase`` adds ``E_SOS`` back.
        Feeding it the phase fraction of the exact gap ground state must
        reproduce the exact ground-state energy of the *physical* Hamiltonian,
        which is what makes the energy shift meaningful.
        """
        data = _build_h2_dfthc_data()
        n_orb = data["N"]
        orbitals = create_test_orbitals(n_orb)
        fh = DFTHCHamiltonianContainer(
            one_body_integrals=data["h1"],
            u_matrices=data["basis_vectors"].flatten(),
            w_matrices=data["two_body_weights"].flatten(),
            wb_matrix=data["identity_weight"],
            orbitals=orbitals,
            core_energy=0.0,
            inactive_fock_matrix=np.zeros((n_orb, n_orb)),
        )
        container = SOSSABuilder().run(factorized_hamiltonian_to_sossa_operator(fh)).get_container()

        h_gap = _build_dfthc_hamiltonian_matrix(
            data["h1"],
            data["basis_vectors"],
            data["two_body_weights"],
            data["identity_weight"],
        )
        gap_energy, _ = _get_ground_state_and_energy(h_gap, n_orb, nalpha=1, nbeta=1)

        # Gap energy -> walk phase fraction, then back through the container decoder.
        phase_fraction = _energy_to_qpe_phase(gap_energy, container.normalization)
        recovered = container.eigenvalue_from_phase(phase_fraction)

        h_physical = _build_physical_hamiltonian_matrix(
            data["h1"],
            data["basis_vectors"],
            data["two_body_weights"],
        )
        exact_energy, _ = _get_ground_state_and_energy(h_physical, n_orb, nalpha=1, nbeta=1)
        assert recovered == pytest.approx(exact_energy, abs=1e-10)

    def test_lambda_eff_is_the_slope_of_the_walk_energy_decoder(self):
        r"""``lambda_eff`` must equal ``sqrt(E_gap (2L - E_gap))`` *and* the decoder slope.

        Phase estimation on this walk resolves an energy to :math:`\sigma` using
        :math:`\pi\lambda_{\text{eff}}/(2\sigma)` queries (:cite:`Low2025`, Eq. (11)), so
        :math:`\lambda_{\text{eff}}` -- not :math:`\Lambda` -- is the quantity that sizes
        a query schedule. It is checked here two independent ways:

        1. Against the closed form evaluated on an ``E_gap`` obtained by diagonalizing
           ``H_gap`` in NumPy, while the builder itself only ever sees the *physical*
           ground-state energy and subtracts ``energy_shift``. The two routes to
           ``E_gap`` share no code, so this simultaneously pins the shift convention:
           ``reference_ground_state_energy`` must be a total energy, core included.
        2. Against the derivative of :meth:`SOSSABlockEncodingContainer.eigenvalue_from_phase`,
           which is what actually converts a phase estimate into an energy. Because
           :math:`E(\varphi) = \Lambda(1 + \cos 2\pi\varphi) + E_{\text{SOS}}`,
           :math:`|\mathrm{d}E/\mathrm{d}\varphi| = 2\pi\lambda_{\text{eff}}` at the
           ground-state phase; the paper differentiates this same inverse in its
           Appendix G. This control never evaluates the closed form, so it would catch a
           formula that agreed with check 1 only because both were wrong the same way.

        The asymptotic :math:`\sqrt{2\Lambda E_{\text{gap}}}` quoted in the paper's
        abstract, and :math:`\Lambda` itself, are asserted *not* to match, so the pin is
        not passing for want of discriminating power.
        """
        data = _build_h2_dfthc_data()
        n_orb = data["N"]
        # The shipped file's core energy is used rather than 0 so that the "total energy"
        # half of the contract is actually under test: with a zero core, passing an
        # active-space-only energy would be indistinguishable from passing a total one.
        fh = DFTHCHamiltonianContainer(
            one_body_integrals=data["h1"],
            u_matrices=data["basis_vectors"].flatten(),
            w_matrices=data["two_body_weights"].flatten(),
            wb_matrix=data["identity_weight"],
            orbitals=create_test_orbitals(n_orb),
            core_energy=data["core_energy"],
            inactive_fock_matrix=np.zeros((n_orb, n_orb)),
        )
        # ``factorized_hamiltonian_to_sossa_operator`` consumes the container, so read the offset off ``fh`` first.
        core_energy = fh.get_core_energy()
        assert core_energy != 0.0, "a zero core energy would make the convention check below vacuous"

        # The builder's only extra input: the physical ground-state energy, core included.
        h_physical = _build_physical_hamiltonian_matrix(data["h1"], data["basis_vectors"], data["two_body_weights"])
        physical_energy, _ = _get_ground_state_and_energy(h_physical, n_orb, nalpha=1, nbeta=1)
        reference_ground_state_energy = physical_energy + core_energy

        operator = factorized_hamiltonian_to_sossa_operator(fh)
        container = (
            SOSSABuilder(reference_ground_state_energy=reference_ground_state_energy).run(operator).get_container()
        )
        lambda_eff = container.lambda_eff

        # (1) Reference from an independently diagonalized H_gap.
        h_gap = _build_dfthc_hamiltonian_matrix(
            data["h1"], data["basis_vectors"], data["two_body_weights"], data["identity_weight"]
        )
        energy_gap, _ = _get_ground_state_and_energy(h_gap, n_orb, nalpha=1, nbeta=1)
        two_lambda = 2.0 * container.normalization
        expected = math.sqrt(energy_gap * (two_lambda - energy_gap))
        assert lambda_eff == pytest.approx(expected, abs=1e-12)

        # (2) Slope of the decoder, evaluated without the closed form.
        phase = _energy_to_qpe_phase(energy_gap, container.normalization)
        step = 1e-6
        slope = (container.eigenvalue_from_phase(phase + step) - container.eigenvalue_from_phase(phase - step)) / (
            2 * step
        )
        assert abs(slope) == pytest.approx(2 * math.pi * lambda_eff, rel=1e-8)

        # Discriminating power: the wrong-but-plausible forms are far outside the tolerance.
        assert lambda_eff < container.normalization
        assert lambda_eff != pytest.approx(math.sqrt(two_lambda * energy_gap), abs=1e-3)
        assert lambda_eff != pytest.approx(container.normalization, abs=1e-3)

        # The core-energy convention is load-bearing, not decorative: the active-space
        # energy sits a full core below the shift, so it must be rejected outright.
        with pytest.raises(ValueError, match="outside the representable window"):
            SOSSABuilder(reference_ground_state_energy=physical_energy).run(operator)

    @pytest.mark.parametrize(
        "mapper_overrides",
        [
            {},
            pytest.param(
                {
                    "outer_prepare_algorithm": "alias_sampling",
                    "coefficient_bit_precision": 4,
                },
                marks=pytest.mark.slow,
            ),
            pytest.param(
                {
                    "inner_prepare_algorithm": "controlled_alias_sampling",
                    "coefficient_bit_precision": 4,
                },
                marks=pytest.mark.slow,
            ),
        ],
        ids=["direct", "alias_outer", "alias_inner"],
    )
    def test_sossa_qpe_features(self, mapper_overrides):
        """QPE of the H2 data over 9 reflection slots on 16 bins, with the direct backends and each alias variant."""
        _run_sossa_unary_qpe(num_queries=8, mapper_kwargs=mapper_overrides)

    @pytest.mark.slow
    def test_unary_qpe_recovers_the_h2_ground_state_energy(self):
        """Recover the H2 ground-state energy end-to-end with unary-iteration QPE.

        Exercises the full production path: SOSSABuilder -> SOSSAMapper ->
        ``MakeUnaryQPECircuit`` -> sparse simulator -> bitstring decoding.
        """
        num_queries = 31
        result, gs_energy, physical_energy, container = _run_sossa_unary_qpe(num_queries)

        # _run_sossa_unary_qpe bounds the *doubled* phase to one bin, and raw_energy is
        # decoded from the canonical phase, which is half of it -- so the canonical phase
        # carries half a bin of uncertainty.
        half_bin = 1.0 / (2.0 * (1 << num_queries.bit_length()))
        exact_phase = _energy_to_qpe_phase(gs_energy, container.normalization)
        # E_gap(phi) = 2*Lambda*cos^2(pi*phi) is monotone across the canonical range
        # [0, 1/2], so the widest energy excursion over the window sits at an edge.
        edges = [min(0.5, max(0.0, exact_phase + sign * half_bin)) for sign in (-1.0, 1.0)]
        tol = max(abs(container.eigenvalue_from_phase(p) - container.metadata.energy_shift - gs_energy) for p in edges)

        assert abs(result.raw_energy - physical_energy) <= tol, (
            f"Energy mismatch: measured={result.raw_energy:.6f}, expected={physical_energy:.6f}, tol={tol:.6f}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Standard QPE through the controlled walk
# ═══════════════════════════════════════════════════════════════════════════════


class TestControlledSOSSAMapper:
    """Tests for the ``sossa`` controlled circuit mapper."""

    @staticmethod
    def _operator():
        factorized = create_random_factorized_hamiltonian(num_orbitals=2, num_ranks=1, num_bases=2, num_copies=1)
        return factorized_hamiltonian_to_sossa_operator(factorized)

    def test_only_the_sossa_controlled_mapper_accepts_the_block_encoding(self):
        """Other controlled mappers reject the SOSSA container."""
        unitary = SOSSABuilder().run(self._operator())

        mappers = set(available("controlled_circuit_mapper"))
        assert "sossa" in mappers
        assert mappers - {"sossa"}, "expected other registered controlled circuit mappers"
        for name in mappers - {"sossa"}:
            with pytest.raises(ValueError, match="not supported"):
                create("controlled_circuit_mapper", name).run(unitary)

    @pytest.mark.parametrize("select_algorithm", ["direct", "qrom_phase_gradient"])
    def test_walk_acts_on_the_block_encoding_register(self, select_algorithm):
        """Controlled-W^p declares the block encoding's width plus its control and gradient, independent of p."""
        operator = self._operator()
        block = create("circuit_mapper", "sossa", select_algorithm=select_algorithm).run(SOSSABuilder().run(operator))
        walk = create("controlled_circuit_mapper", "sossa", select_algorithm=select_algorithm).run(
            SOSSABuilder(power=4).run(operator)
        )

        assert walk.num_qubits == 1 + block.num_qubits
        gradient = walk.metadata.num_phase_gradient_ancillas
        assert gradient == block.metadata.num_phase_gradient_ancillas
        expected = (
            create("controlled_circuit_mapper", "sossa").settings().get("rotation_bit_precision")
            if select_algorithm == "qrom_phase_gradient"
            else 0
        )
        assert gradient == expected

    def test_target_indices_are_rejected(self):
        """The walk acts on a fixed register, so an explicit target layout is refused rather than ignored."""
        unitary = SOSSABuilder().run(self._operator())
        with pytest.raises(ValueError, match="does not support target_indices"):
            create("controlled_circuit_mapper", "sossa", target_indices=[0]).run(unitary)

    def test_estimate_cache_name_identifies_the_walk_but_not_its_power(self):
        """Distinct walks get distinct resource-estimation cache names; the powers of one walk share one."""
        operator = self._operator()
        other = create_random_factorized_hamiltonian(num_orbitals=2, num_ranks=1, num_bases=2, num_copies=1, seed=7)

        def cache_name(power=1, other_operator=None, **settings):
            unitary = SOSSABuilder(power=power).run(other_operator or operator)
            walk = create("controlled_circuit_mapper", "sossa", **settings).run(unitary)
            return walk._qsharp_factory.parameter["cacheName"]

        reference = cache_name()
        assert cache_name(power=4) == reference
        assert cache_name(rotation_bit_precision=6) != reference
        assert cache_name(select_algorithm="direct") != reference
        assert cache_name(other_operator=factorized_hamiltonian_to_sossa_operator(other)) != reference

    @pytest.mark.parametrize("inner", ["controlled_alias_sampling", "one_hot"])
    def test_standard_qpe_shares_oracles_only_within_one_build(self, monkeypatch, inner):
        """Build the expensive oracles once per circuit, not once per bit or once per builder."""
        problem = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient=False)
        builder = create(
            "qpe_circuit_builder",
            "qdk_standard",
            num_bits=3,
            unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
            controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", "sossa", inner_prepare_algorithm=inner),
        )
        build = SOSSAMapper.build_block_encoding_ops
        builds = []
        contexts = []

        def record_build(mapper, container):
            """Record real oracle construction without substituting a mock walk."""
            builds.append(container.power)
            contexts.append(copy_context())
            return build(mapper, container)

        monkeypatch.setattr(SOSSAMapper, "build_block_encoding_ops", record_build)
        for attempt in (1, 2):
            (circuit,) = builder.run(state_preparation=problem["state_prep"], qubit_hamiltonian=problem["operator"])
            # Standard QPE starts at the most significant bit but still needs all three powers.
            assert builds == [4] * attempt
            assert len(circuit._qsharp_factory.parameter["controlledUnitary"]) == 3

        # A task spawned during construction must not inherit a completed build's Q# closures.
        contexts[0].run(builder._create_controlled_circuit, problem["operator"], 1)
        assert builds == [4, 4, 1]

    def test_estimate_counts_every_walk_step_in_either_direction(self):
        """The cached estimate counts power steps of W or W†, whichever direction runs first."""
        # Define the test operation before building the walk: evaluating new Q# invalidates earlier closures.
        context = get_qsharp_context()
        context.eval(
            "operation SOSSAWalkTestEstimate(walk : (Qubit, Qubit[]) => Unit is Adj, numQubits : Int, "
            "adjointFirst : Bool, thenForward : Bool) : Unit {"
            " use control = Qubit(); use targets = Qubit[numQubits];"
            " if adjointFirst { Adjoint walk(control, targets); } else { walk(control, targets); }"
            " if thenForward { walk(control, targets); }"
            " ResetAll([control] + targets); }"
        )
        operator = self._operator()

        def counts(power, adjoint_first=False, then_forward=False):
            walk = create("controlled_circuit_mapper", "sossa").run(SOSSABuilder(power=power).run(operator))
            logical = context.logical_counts(
                context.code.SOSSAWalkTestEstimate, walk._qsharp_op, walk.num_qubits - 1, adjoint_first, then_forward
            )
            return np.array([logical[key] for key in ("rotationCount", "cczCount", "measurementCount")])

        step = counts(1)
        assert step.all(), f"one walk step should use every counted resource: {step}"
        np.testing.assert_array_equal(counts(3), 3 * step)
        np.testing.assert_array_equal(counts(3, adjoint_first=True), 3 * step)
        np.testing.assert_array_equal(counts(1, adjoint_first=True, then_forward=True), 2 * step)


@pytest.mark.parametrize(
    ("select_algorithm", "prepare_consumes_gradient"),
    [
        pytest.param("qrom_phase_gradient", False, id="gradient_walk"),
        pytest.param("qrom_phase_gradient", True, id="gradient_walk_and_prep"),
        pytest.param("direct", False, id="gradient_free_walk"),
    ],
)
def test_controlled_walk_qpe_measures_the_walk_phase(select_algorithm, prepare_consumes_gradient):
    """Standard QPE through the controlled SOSSA walk measures phi or 1 - phi exactly."""
    walk = {
        "unitary_builder": AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
        "controlled_circuit_mapper": AlgorithmRef(
            "controlled_circuit_mapper",
            "sossa",
            outer_prepare_algorithm=AlgorithmRef("state_prep", "dense_pure_state"),
            inner_prepare_algorithm="direct",
            select_algorithm=select_algorithm,
            rotation_bit_precision=_EXACT_PHASE_ROTATION_BITS,
        ),
    }
    three_eighths = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient)

    qpe = StandardPhaseEstimation(shots=8)
    qpe.settings().set("qpe_circuit_builder", AlgorithmRef("qpe_circuit_builder", "qdk_standard", num_bits=3, **walk))
    qpe.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_sparse_state_simulator", seed=7))
    result = qpe.run(qubit_hamiltonian=three_eighths["operator"], state_preparation=three_eighths["state_prep"])
    assert any(result.phase_fraction == pytest.approx(phase, abs=1e-12) for phase in (3.0 / 8.0, 5.0 / 8.0)), (
        f"measured phase {result.phase_fraction}, not 3/8 or 5/8"
    )
    assert result.raw_energy == pytest.approx(three_eighths["energy"], abs=1e-9)

    # The driver keeps only the peak, so read every shot of the circuits directly.
    inputs = {"state_preparation": three_eighths["state_prep"], "qubit_hamiltonian": three_eighths["operator"]}
    (circuit,) = create("qpe_circuit_builder", "qdk_standard", num_bits=3, **walk).run(**inputs)
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=7).run(circuit, shots=16).bitstring_counts
    assert set(counts) <= {"011", "101"}, f"shots leaked off 3/8 and 5/8: {counts}"

    # A one-bit register measures 1 with probability (1 - cos 2 pi phi) / 2.
    (circuit,) = create("qpe_circuit_builder", "qdk_standard", num_bits=1, **walk).run(**inputs)
    shots = 64
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=7).run(circuit, shots=shots).bitstring_counts
    probability_one = 0.5 * (1.0 - math.cos(2.0 * math.pi * 3.0 / 8.0))
    tolerance = 4.0 * math.sqrt(shots * probability_one * (1.0 - probability_one))
    assert abs(counts.get("1", 0) - shots * probability_one) <= tolerance, (
        f"expected about {shots * probability_one:.1f} of {shots} shots on 1, got {counts}"
    )


@pytest.mark.parametrize("combine_iterations", [False, True])
def test_iterative_qpe_rejects_the_controlled_walk(combine_iterations):
    """Iterative QPE refuses the SOSSA walk, whose +-phi branches its phase feedback cannot separate."""
    problem = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient=False)
    builder = create(
        "qpe_circuit_builder",
        "qdk_iterative",
        num_bits=3,
        combine_iterations=combine_iterations,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
        controlled_circuit_mapper=AlgorithmRef(
            "controlled_circuit_mapper",
            "sossa",
            outer_prepare_algorithm=AlgorithmRef("state_prep", "dense_pure_state"),
            inner_prepare_algorithm="direct",
            select_algorithm="direct",
        ),
    )
    with pytest.raises(ValueError, match="Iterative phase estimation does not support the SOSSA block encoding"):
        builder.run(state_preparation=problem["state_prep"], qubit_hamiltonian=problem["operator"])


def test_controlled_walk_with_alias_sampling_inner_prepare():
    """The default controlled alias-sampling inner PREPARE is identity with control off and keeps the walk phase.

    The coefficient precision is kept small because the simulation cost grows quickly with it.
    """
    mapper_settings = {
        "outer_prepare_algorithm": AlgorithmRef("state_prep", "dense_pure_state"),
        "inner_prepare_algorithm": "controlled_alias_sampling",
        "select_algorithm": "direct",
        "coefficient_bit_precision": 2,
        "rotation_bit_precision": _EXACT_PHASE_ROTATION_BITS,
    }
    # Define the test operation before building the walk: evaluating new Q# invalidates earlier closures.
    context = get_qsharp_context()
    context.eval(
        "operation SOSSAWalkTestControlOff(walk : (Qubit, Qubit[]) => Unit is Adj, numSystemQubits : Int, "
        "numQubits : Int) : Result[] {"
        " use control = Qubit(); use targets = Qubit[numQubits];"
        " within { ApplyToEachA(Ry(0.7, _), targets[...numSystemQubits - 1]); }"
        " apply { walk(control, targets); }"
        " MResetEachZ([control] + targets) }"
    )
    problem = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient=False)
    unitary = SOSSABuilder().run(problem["operator"])
    walk = create("controlled_circuit_mapper", "sossa", **mapper_settings).run(unitary)
    assert walk.metadata.num_phase_gradient_ancillas == 0
    num_system_qubits = unitary.get_num_system_qubits()

    # Control off: rotate the system into a generic state, apply the walk, undo the rotation, and expect |0...0>.
    control_off = Circuit(
        qsharp_factory=QsharpFactoryData(
            program=context.code.SOSSAWalkTestControlOff,
            parameter={
                "walk": walk._qsharp_op,
                "numSystemQubits": num_system_qubits,
                "numQubits": walk.num_qubits - 1,
            },
        )
    )
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=7).run(control_off, shots=8).bitstring_counts
    assert counts == {"0" * walk.num_qubits: 8}, f"control-off walk is not the identity: {counts}"

    # Standard QPE: the eigenvalues of W are exp(+-2 pi i 3/8), i.e. bins 011 and 101 of a 3-bit register.
    # Alias sampling quantizes the inner coefficients to coefficient_bit_precision bits, which can move the
    # walk phase slightly, so allow a small fraction of shots to leak off those bins.
    (circuit,) = create(
        "qpe_circuit_builder",
        "qdk_standard",
        num_bits=3,
        unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
        controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", "sossa", **mapper_settings),
    ).run(state_preparation=problem["state_prep"], qubit_hamiltonian=problem["operator"])
    shots = 16
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=7).run(circuit, shots=shots).bitstring_counts
    on_peak = counts.get("011", 0) + counts.get("101", 0)
    assert on_peak >= shots - 1, f"shots leaked off 3/8 and 5/8: {counts}"
    assert min(counts.get("011", 0), counts.get("101", 0)) > 0, f"expected both +-phi peaks: {counts}"


def test_subspace_marking_allocates_the_walk_scratch_and_shared_gradient():
    """QPE subspace marking sizes its ancillas from the QPE register, not from the SOSSA container."""
    mapper_settings = {
        "outer_prepare_algorithm": AlgorithmRef("state_prep", "dense_pure_state"),
        "inner_prepare_algorithm": "direct",
        "select_algorithm": "qrom_phase_gradient",
        "rotation_bit_precision": _EXACT_PHASE_ROTATION_BITS,
    }
    operator = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient=False)["operator"]
    unitary = SOSSABuilder().run(operator)
    walk = create("controlled_circuit_mapper", "sossa", **mapper_settings).run(unitary)
    num_system_qubits = unitary.get_num_system_qubits()
    assert walk.num_qubits > unitary.get_num_qubits(), "the walk must need registers the container omits"

    bound = unitary.get_container().eigenvalue_from_phase(3.0 / 8.0)
    oracle = create(
        "amplitude_amplification_oracle",
        "qdk_qpe_subspace",
        energy_lower_bound=bound,
        qpe_circuit_builder=AlgorithmRef(
            "qpe_circuit_builder",
            "qdk_standard",
            num_bits=3,
            unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
            controlled_circuit_mapper=AlgorithmRef("controlled_circuit_mapper", "sossa", **mapper_settings),
        ),
    ).run(operator)

    assert oracle._qsharp_factory.parameter["numSignalAncillas"] == walk.num_qubits - 1 - num_system_qubits
    counts = create("circuit_executor", "qdk_sparse_state_simulator", seed=7).run(oracle, shots=4).bitstring_counts
    assert sum(counts.values()) == 4


@pytest.mark.parametrize("phase_bin", [1, 2, 3])
def test_subspace_marks_both_conjugate_walk_bins_at_an_exact_energy_bound(phase_bin):
    """A bound at a bin's own energy marks that bin and its +-phi partner alike."""
    operator = _exact_walk_phase_problem(3.0 / 8.0, prepare_consumes_gradient=False)["operator"]
    container = SOSSABuilder().run(operator).get_container()
    bound = container.eigenvalue_from_phase(phase_bin / 8)

    marked = {
        b for start, stop in QPESubspaceMarking._marked_phase_bins(bound, container, 3) for b in range(start, stop)
    }

    assert {phase_bin, 8 - phase_bin} <= marked
    assert all((8 - b) % 8 in marked for b in marked)


# ═══════════════════════════════════════════════════════════════════════════════
# Resource estimation
# ═══════════════════════════════════════════════════════════════════════════════


class TestSOSSAResourceEstimation:
    """Logical-resource estimation of the SOSSA unary-iteration QPE circuit."""

    @staticmethod
    def _resource_circuit(molecule, num_queries, compute_capacity=-1, **select_settings):
        """Build unary QPE for the shipped H2 data or the random Fe2S2-20 fixture."""
        if molecule == "H2":
            hamiltonian = Hamiltonian.from_json_file(H2_DFTHC_EXAMPLE)
            num_pairs = 1
        else:
            hamiltonian = Hamiltonian(
                create_random_factorized_hamiltonian(num_orbitals=20, num_ranks=14, num_bases=15, num_copies=5)
            )
            num_pairs = 15
        orbitals = hamiltonian.get_orbitals()
        num_orbitals = orbitals.get_num_molecular_orbitals()
        operator = create("qubit_mapper", "sum_of_squares").run(
            hamiltonian, MajoranaMapping.jordan_wigner(2 * num_orbitals)
        )

        hf_config = Configuration.canonical_hf_configuration(num_pairs, num_pairs, num_orbitals)
        reference = Wavefunction(StateVectorContainer(hf_config, orbitals))
        state_prep = create("state_prep", "sparse_isometry").run(reference)

        builder = create(
            "qpe_circuit_builder",
            "qdk_unary",
            num_queries=num_queries,
            compute_capacity=compute_capacity,
            circuit_mapper=_sossa_circuit_mapper_ref(
                outer_prepare_algorithm="alias_sampling",
                inner_prepare_algorithm="controlled_alias_sampling",
                select_algorithm="qrom_phase_gradient",
                coefficient_bit_precision=11,
                rotation_bit_precision=15,
                **select_settings,
            ),
            unitary_builder=AlgorithmRef("hamiltonian_unitary_builder", "sossa"),
        )
        return builder.run(state_preparation=state_prep, qubit_hamiltonian=operator)[0]

    @classmethod
    def _fe2s2_logical_counts(cls, **select_settings):
        """Estimate Fe2S2-20 while varying only SELECT rotation settings."""
        circuit = cls._resource_circuit("Fe2S2", 10_162, **select_settings)
        counts = circuit.estimate().logical_counts
        return counts["numQubits"], counts["cczCount"] + counts["ccixCount"]

    @pytest.mark.parametrize("molecule", ["H2", "Fe2S2"])
    def test_estimate_caching_preserves_logical_and_trace_counts(
        self, qsharp_test_context, qsharp_uncached_test_context, molecule
    ):
        """Compare all-compute estimates with and without estimate caching."""
        ids = pytest.importorskip("qdk.qre.instruction_ids")
        logical_counts = []
        trace_counts = []
        for context in (qsharp_test_context, qsharp_uncached_test_context):
            with use_qsharp_context(context):
                circuit = self._resource_circuit(molecule, num_queries=2)
            logical = circuit.estimate().logical_counts
            trace = native_trace(circuit)
            gates = trace.gate_counts

            # The trace records T rotations as RZ and samples measurement-dependent Clifford corrections.
            assert trace.total_qubits == logical["numQubits"]
            assert gates[ids.CCX] == logical["cczCount"] + logical["ccixCount"]
            assert gates[ids.RZ] == logical["rotationCount"] + logical["tCount"]
            assert gates[ids.MEAS_RESET_Z] == logical["measurementCount"]
            logical_counts.append({key: value for key, value in logical.items() if key != "rotationDepth"})
            trace_counts.append((gates[ids.CCX], gates[ids.RZ], gates[ids.MEAS_RESET_Z]))

        assert logical_counts[0] == logical_counts[1]
        assert trace_counts[0] == trace_counts[1]

    def test_fe2s2_logical_resource_estimate(self):
        """Pin the Fe2S2-20 logical cost of the circuit that actually runs.

        Uses a random factorized Hamiltonian rather than the H2 data because the point is
        to exercise the register widths at ``(N, R, B, C) = (20, 14, 15, 5)``, not to
        recover an energy.
        Tolerance is estimator noise only; re-measure and re-pin when design changes move it.
        """
        num_qubits, toffoli_count = self._fe2s2_logical_counts()

        assert toffoli_count == pytest.approx(41_715_063, rel=0.01)
        assert num_qubits == 467

    def test_fe2s2_streamed_logical_resource_estimate(self):
        """Pin the streamed Fe2S2 cost with the default ``select_swap`` lookup."""
        # Two passes reach the 379-qubit PREPARE floor.
        num_qubits, toffoli_count = self._fe2s2_logical_counts(max_givens_rotation_batches=2)

        assert num_qubits == 379
        assert toffoli_count == pytest.approx(59_498_563, rel=0.01)

    def test_fe2s2_streamed_select_logical_resource_estimate(self):
        """Pin the streamed Fe2S2 cost with the plain ``select`` lookup."""
        num_qubits, toffoli_count = self._fe2s2_logical_counts(max_givens_rotation_batches=2, lookup_method="select")

        assert num_qubits == 340
        assert toffoli_count == pytest.approx(79_954_669, rel=0.01)
