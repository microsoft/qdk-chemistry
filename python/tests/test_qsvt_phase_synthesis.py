"""Classical checks of QSVT phase synthesis in the QDK projector convention."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from collections.abc import Callable

import numpy as np
import pytest
from numpy.polynomial import chebyshev

from qdk_chemistry.algorithms.hamiltonian_unitary_builder.qsvt import synthesize_qsvt_phases


def _projected_response(phases: tuple[float, ...], signal: float) -> float:
    complement = np.sqrt(1 - signal**2)
    oracle = np.array([[signal, complement], [complement, -signal]])
    state = np.array([1.0, 0.0], dtype=complex)
    for index, phase in enumerate(phases):
        if index:
            state = oracle @ state
        state = np.diag(np.exp([1j * phase, -1j * phase])) @ state
    return float(state[0].real)


@pytest.mark.parametrize("coefficients", [(0.0,), (-0.4,), (0.0, 0.0, -0.75), (-0.1, 0.0, 0.6), (0.0, 0.25, 0.0, 0.25)])
def test_synthesized_response(coefficients: tuple[float, ...]) -> None:
    """The real success response, not the nonunique phase vector, is the contract."""
    plan = synthesize_qsvt_phases(chebyshev_coefficients=coefficients, tolerance=1e-9)
    assert len(plan.phases) == len(coefficients)
    assert plan.chebyshev_coefficients == coefficients
    assert plan.parity == (len(coefficients) - 1) % 2
    assert plan.residual <= 1e-9
    grid = np.linspace(-1, 1, 41)
    actual = [_projected_response(plan.phases, signal) for signal in grid]
    np.testing.assert_allclose(actual, chebyshev.chebval(grid, coefficients), atol=1e-9, rtol=0)


@pytest.mark.parametrize(
    ("target", "degree"),
    [(lambda x: np.tanh(20 * x), 101), (lambda x: np.exp(-((30 * x) ** 2)), 100)],
    ids=["odd-step", "even-window"],
)
def test_filter_degree_response(target: Callable[[np.ndarray], np.ndarray], degree: int) -> None:
    """Energy filters need degrees far above the hand-checked cases, where a stalled solver would first show."""
    nodes = chebyshev.chebpts1(degree + 1)
    coefficients = chebyshev.chebfit(nodes, target(nodes), degree)
    coefficients[1 - degree % 2 :: 2] = 0.0
    grid = np.cos(np.linspace(0.0, np.pi, 2001))
    coefficients *= 0.9 / np.abs(chebyshev.chebval(grid, coefficients)).max()
    plan = synthesize_qsvt_phases(coefficients, tolerance=1e-9)
    assert len(plan.phases) == degree + 1
    actual = [_projected_response(plan.phases, signal) for signal in grid[::50]]
    np.testing.assert_allclose(actual, chebyshev.chebval(grid[::50], coefficients), atol=1e-9, rtol=0)


@pytest.mark.parametrize(("coefficients", "message"), [([0.1, 0.2], "parity"), ([0.0, 1.0, 0.0, -1.0], "bounded")])
def test_rejects_inadmissible_polynomials(coefficients: list[float], message: str) -> None:
    """The odd polynomial T1 - T3 exceeds one inside the interval, but not at -1, 0 or 1."""
    with pytest.raises(ValueError, match=message):
        synthesize_qsvt_phases(coefficients)


@pytest.mark.parametrize("coefficients", [(-0.1, 0.0, 0.6), (0.0, 0.25, 0.0, 0.25)])
def test_matches_pennylane_qsvt(coefficients: tuple[float, ...]) -> None:
    """Compare both sets of angles in PennyLane's circuit, independently of our scalar recurrence."""
    qml = pytest.importorskip("pennylane")
    plan = synthesize_qsvt_phases(coefficients)
    reference = qml.poly_to_angles(chebyshev.cheb2poly(coefficients), "QSVT", angle_solver="root-finding")
    for signal in np.linspace(-1.0, 1.0, 41):
        encoding = qml.BlockEncode(np.array([[signal]]), wires=[0])
        responses = []
        for angles in (plan.phases, reference):
            projectors = [qml.PCPhase(float(angle), dim=1, wires=[0]) for angle in angles]
            responses.append(qml.matrix(qml.QSVT(encoding, projectors))[0, 0].real)
        np.testing.assert_allclose(responses, chebyshev.chebval(signal, coefficients), atol=1e-9, rtol=0.0)
