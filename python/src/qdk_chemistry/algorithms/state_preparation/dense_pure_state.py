"""QDK/Chemistry dense pure-state preparation algorithm."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from qdk_chemistry.data import Wavefunction
from qdk_chemistry.data.circuit import Circuit, QsharpFactoryData
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .state_preparation import StatePreparation

__all__: list[str] = ["DensePureStatePreparation"]


class DensePureStatePreparation(StatePreparation):
    r"""State preparation using a real-amplitude tree of multiplexed :math:`R_y` rotations.

    This is the simplest dense amplitude-loading strategy: given an arbitrary
    real-valued amplitude vector, it prepares the corresponding state on a qubit
    register with at most :math:`2^n - 1` rotations, the signs riding on the last level.

    """

    def __init__(self):
        """Initialize the DensePureStatePreparation."""
        super().__init__()

    def name(self) -> str:
        """Return the algorithm name.

        Returns:
            str: The name ``"dense_pure_state"``.

        """
        return "dense_pure_state"

    def _run_impl(self, wavefunction: Wavefunction) -> Circuit:
        """Prepare a quantum circuit from a Wavefunction using the real-amplitude Ry tree.

        Builds a dense statevector directly from the wavefunction's
        determinants and coefficients, normalizes it, and wraps it in a
        Q# ``StatePreparation`` circuit.

        Args:
            wavefunction: The target wavefunction to prepare.

        Returns:
            Circuit: A Circuit object implementing the state preparation.

        """
        statevector, n_qubits = self._dense_state_vector(wavefunction, "Dense state preparation")
        row_map = list(range(n_qubits - 1, -1, -1))
        state_prep_params = QSHARP_UTILS.StatePreparation.StatePreparationParams(
            rowMap=row_map,
            stateVector=statevector.tolist(),
            expansionOps=[],
            numQubits=n_qubits,
        )

        qsharp_op = QSHARP_UTILS.StatePreparation.MakeStatePreparationOp(state_prep_params)
        qsharp_factory = QsharpFactoryData(
            program=QSHARP_UTILS.StatePreparation.MakeStatePreparationCircuit,
            parameter=vars(state_prep_params),
        )
        return Circuit(
            qsharp_op=qsharp_op, qsharp_factory=qsharp_factory, encoding="jordan-wigner", num_qubits=n_qubits
        )
