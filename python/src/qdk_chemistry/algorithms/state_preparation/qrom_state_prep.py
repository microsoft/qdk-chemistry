"""QDK/Chemistry QROM-based state preparation algorithm."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import numpy as np

from qdk_chemistry.data import Settings, Wavefunction
from qdk_chemistry.data.circuit import Circuit, CircuitMetadata, QsharpFactoryData
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .state_preparation import StatePreparation

__all__: list[str] = ["QROMStatePreparation", "QROMStatePreparationSettings"]


class QROMStatePreparationSettings(Settings):
    """Settings for :class:`QROMStatePreparation`."""

    def __init__(self):
        """Initialize the QROMStatePreparationSettings."""
        super().__init__()
        self._set_default(
            "rotation_bit_precision",
            "int",
            10,
            "Number of bits of precision used for the QROM-loaded Ry rotation angles. "
            "The upper bound of 30 is a sanity limit as 2^-30 is already far "
            "below chemical accuracy.",
            (1, 30),
        )
        self._set_default(
            "allocate_phase_gradient",
            "bool",
            True,
            "Whether to allocate and initialize the phase gradient register internally.",
        )
        self._set_default(
            "max_swap_address_bits",
            "int",
            -1,
            "Upper bound on the address width k of each angle level's select-swap network, which routes "
            "2^k rotation words. -1 lets each level pick the width with the fewest Toffolis, 0 forces a "
            "plain lookup, and a positive value limits each level to widths at or below it. Each level "
            "erases its load by measurement or a repeated lookup, whichever costs fewer Toffolis.",
            (-1, 30),
        )


class QROMStatePreparation(StatePreparation):
    r"""State preparation using Quantum Read-Only Memory (QROM) based multiplexed rotations.

    Prepares an arbitrary n-qubit state using n layers of multiplexed Ry rotations,
    where each layer's angles are loaded from a QROM table.
    """

    def __init__(
        self, rotation_bit_precision: int = 10, allocate_phase_gradient: bool = True, max_swap_address_bits: int = -1
    ):
        """Initialize QROMStatePreparation.

        Args:
            rotation_bit_precision: Number of bits for multiplexed :math:`R_y`
                angle precision. Higher values give more accurate rotations.
                Defaults to 10. Equivalent to setting the ``rotation_bit_precision``
                entry of ``settings()``.
            allocate_phase_gradient: Allocate and initialize the phase gradient register internally. Defaults to True.
            max_swap_address_bits: Cap on each level's select-swap address width; -1 picks the fewest Toffolis.

        """
        super().__init__()
        self._settings = QROMStatePreparationSettings()
        self._settings.set("rotation_bit_precision", rotation_bit_precision)
        self._settings.set("allocate_phase_gradient", allocate_phase_gradient)
        self._settings.set("max_swap_address_bits", max_swap_address_bits)

    def name(self) -> str:
        """Return the algorithm name."""
        return "qrom"

    def _run_impl(self, wavefunction: Wavefunction) -> Circuit:
        r"""State preparation using QROM-based SBM decomposition from a Wavefunction.

        Args:
            wavefunction: The target wavefunction.

        Returns:
            Circuit: A Circuit wrapping the Q# QROM state prep callable and factory.

        Raises:
            ValueError: If the wavefunction has no coefficients, has an imaginary part, or
                contains a non-finite coefficient.

        """
        params = self._build_params(wavefunction)
        allocate_phase_gradient = bool(self._settings.get("allocate_phase_gradient"))

        if allocate_phase_gradient:
            # Self-contained: the gradient is allocated and prepared inside the callable.
            qsharp_op = QSHARP_UTILS.QROMStatePrep.MakeQROMStatePrepOp(params)
            num_qubits = params.numStateQubits
            num_gradient_ancillas = 0
        else:
            # The caller owns `qs[n..n + bRot - 1]`, must leave the gradient in it, and must
            # exclude it from any reflection about |0>. An end to end circuit pays for the
            # gradient once.
            qsharp_op = QSHARP_UTILS.QROMStatePrep.MakeQROMStatePrepOpWithPhaseGradient(params)
            num_qubits = params.numStateQubits + params.rotationBitPrecision
            num_gradient_ancillas = params.rotationBitPrecision
        # Both branches share one factory: an exported circuit has no caller to own the
        # gradient, so it always allocates and prepares its own.
        qsharp_factory = QsharpFactoryData(
            program=QSHARP_UTILS.QROMStatePrep.MakeQROMStatePrepCircuit,
            parameter={
                "amplitudes": params.amplitudes,
                "rotationBitPrecision": params.rotationBitPrecision,
                "numStateQubits": params.numStateQubits,
                "maxSwapBits": params.maxSwapBits,
            },
        )

        return Circuit(
            qsharp_op=qsharp_op,
            qsharp_factory=qsharp_factory,
            encoding="jordan-wigner",
            num_qubits=num_qubits,
            metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_ancillas),
        )

    def _build_params(self, wavefunction: Wavefunction):
        """Validate a wavefunction and build the Q# parameter record for it.

        Args:
            wavefunction: The target wavefunction.

        Returns:
            The Q# ``QROMStatePrepParams`` record.

        Raises:
            ValueError: If the wavefunction has no coefficients, has an imaginary part, is
                too wide to densify, or holds an all-zero coefficient vector or one that is
                non-finite before or after squaring.

        """
        coeffs, num_state_qubits = self._dense_state_vector(wavefunction, "QROM state preparation")
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("QROM state preparation requires finite coefficients.")
        if not np.all(np.isfinite(coeffs**2)):
            raise ValueError("QROM state preparation overflows to infinity when squaring; rescale first.")
        if not np.any(coeffs != 0.0):
            raise ValueError("QROM state preparation requires at least one non-zero coefficient.")

        return QSHARP_UTILS.QROMStatePrep.QROMStatePrepParams(
            amplitudes=coeffs.tolist(),
            rotationBitPrecision=int(self._settings.get("rotation_bit_precision")),
            numStateQubits=num_state_qubits,
            maxSwapBits=int(self._settings.get("max_swap_address_bits")),
        )
