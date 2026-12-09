r"""Classical QSVT phase synthesis in the projector convention :math:`D(\phi)=\exp(i\phi(2\Pi-I))`."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy
from numpy.polynomial import chebyshev
from numpy.typing import NDArray
from scipy.fft import dct
from scipy.optimize import root

from qdk_chemistry.data.unitary_representation.containers.qsvt import QSVTContainer

__all__ = ["QSVTPhasePlan", "synthesize_qsvt_phases"]


@dataclass(frozen=True)
class QSVTPhasePlan:
    """Immutable synthesis result for the real, coherently extractable QSVT response.

    The convention identifier specifies angle order, sign and response component.

    Attributes:
        phases: Projector angles in radians, first applied to last applied.
        chebyshev_coefficients: Original input coefficients, in ascending order including any trailing zeros.
        residual: Numerically reconstructed Chebyshev coefficient one-norm of the response minus the target.
        solver: Synthesis method and, for numerical solves, the SciPy version.

    """

    phases: tuple[float, ...]
    chebyshev_coefficients: tuple[float, ...]
    residual: float
    solver: str
    convention: ClassVar[str] = QSVTContainer.convention

    @property
    def parity(self) -> int:
        """Return 0 for even and 1 for odd; the zero polynomial is represented as even."""
        return (len(self.phases) - 1) % 2


def _real_response(phases: NDArray[np.float64], signals: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Propagate the first column through alternating projector phases and the scalar Hermitian block encoding."""
    complement = np.sqrt((1 - signals) * (1 + signals))
    upper = np.full(signals.shape, np.exp(1j * phases[0]), dtype=complex)
    lower = np.zeros_like(upper)
    for rotation in np.exp(1j * phases[1:]):
        upper, lower = (
            rotation * (signals * upper + complement * lower),
            rotation.conjugate() * (complement * upper - signals * lower),
        )
    return upper.real


def _symmetric_phases(coefficients: NDArray[np.float64], tolerance: float) -> NDArray[np.float64]:
    r"""Fit symmetric QSP phases on the independent positive Chebyshev nodes (Dong et al., arXiv:2002.11649).

    For the scalar reflection B, the QSP signal is W = i D(-pi/4) B D(-pi/4).
    Thus each interior phase shifts by -pi/2 and each endpoint by -pi/4. The extra
    (degree-1)pi/2 at one endpoint turns the imaginary symmetric-QSP response into
    the real QSVT response. At zero symmetric phases the real response is zero.
    """
    degree = len(coefficients) - 1
    indices = np.arange(degree + 1)
    paired_indices = np.minimum(indices, degree - indices)
    offsets = np.full(degree + 1, -np.pi / 2)
    offsets[[0, -1]] = -np.pi / 4
    offsets[0] += ((degree - 1) % 4) * np.pi / 2

    num_unknowns = degree // 2 + 1
    signals = chebyshev.chebpts1(2 * num_unknowns)[num_unknowns:]
    target = chebyshev.chebval(signals, coefficients)

    def equations(reduced: NDArray[np.float64]) -> NDArray[np.float64]:
        return _real_response(offsets + reduced[paired_indices], signals) - target

    solution = root(equations, np.zeros(num_unknowns), method="hybr", options={"xtol": min(tolerance, 1e-10)})
    return offsets + solution.x[paired_indices]


def synthesize_qsvt_phases(
    chebyshev_coefficients: Sequence[float] | np.ndarray, *, tolerance: float = 1e-8
) -> QSVTPhasePlan:
    r"""Synthesize projector phases for a real, definite-parity polynomial bounded by one on [-1, 1].

    For effective degree d, apply the d+1 phases in returned order, starting with a phase and
    interleaving the block encoding and its adjoint, beginning with the forward encoding. The
    target is the real part of the resulting scalar success amplitude, not its magnitude.
    This numerical solver is intended for modest degrees and does not rescale the target.
    The residual is computed from all coefficients of the error polynomial on Chebyshev-Lobatto
    nodes. Since each Chebyshev basis function has magnitude at most one on the interval, their
    coefficient one-norm bounds the uniform error up to floating-point roundoff.

    Args:
        chebyshev_coefficients: One-dimensional coefficients with entry k multiplying the first-kind polynomial T_k.
        tolerance: Positive finite absolute error allowed in the reconstructed response on [-1, 1].

    Returns:
        A phase plan with angles in radians and the achieved numerical residual.

    Raises:
        ValueError: If the input is empty, nonfinite, nonreal, mixed-parity, unbounded, or the tolerance is invalid.
        RuntimeError: If the synthesized response does not meet the requested tolerance.

    Examples:
        >>> plan = synthesize_qsvt_phases([0.0, 0.25, 0.0, 0.25])
        >>> len(plan.phases), plan.parity
        (4, 1)

    """
    if not 0 < tolerance < np.inf:
        raise ValueError("tolerance must be positive and finite.")
    raw = np.asarray(chebyshev_coefficients)
    if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iufc" or np.any(raw.imag != 0):
        raise ValueError("Expected a nonempty one-dimensional array of real Chebyshev coefficients.")
    original = np.asarray(raw.real, dtype=float)
    if not np.all(np.isfinite(original)):
        raise ValueError("Chebyshev coefficients must be finite.")
    coefficients = chebyshev.chebtrim(original)
    degree = len(coefficients) - 1
    if np.any(coefficients[1 - degree % 2 :: 2]):
        raise ValueError("QSVT requires definite parity: the polynomial must be even or odd.")
    if np.sum(np.abs(coefficients)) > 1:
        roots = chebyshev.chebroots(chebyshev.chebder(coefficients))
        interior = roots.real[(np.abs(roots.imag) < 1e-12) & (np.abs(roots.real) < 1)]
        peak = np.max(np.abs(chebyshev.chebval(np.r_[-1.0, interior, 1.0], coefficients)))
        if peak > 1 + 16 * np.finfo(float).eps:
            raise ValueError(f"Polynomial must be bounded by one on [-1, 1]; found magnitude {peak:.12g}.")

    if np.count_nonzero(coefficients) <= 1:
        phases = np.full(degree + 1, np.pi / 2)
        phases[0] = 0.0
        phases[-1] = np.arccos(np.clip(coefficients[-1], -1, 1)) - max(0, degree - 1) * np.pi / 2
        solver = "analytic_chebyshev"
    else:
        phases = _symmetric_phases(coefficients, tolerance)
        solver = f"scipy-{scipy.__version__}:hybr"

    if degree:
        nodes = np.cos(np.pi * np.arange(degree + 1) / degree)
        error = _real_response(phases, nodes) - chebyshev.chebval(nodes, coefficients)
        error_coefficients = dct(error, type=1) / degree
        error_coefficients[[0, -1]] *= 0.5
        residual = float(np.sum(np.abs(error_coefficients)))
    else:
        residual = float(abs(np.cos(phases[0]) - coefficients[0]))
    if not residual <= tolerance:
        raise RuntimeError(f"QSVT phase synthesis residual {residual:.3g} exceeds tolerance {tolerance:.3g}.")

    return QSVTPhasePlan(tuple(map(float, phases)), tuple(map(float, original)), residual, solver)
