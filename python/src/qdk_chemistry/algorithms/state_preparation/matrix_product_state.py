"""Matrix Product State (MPS) state preparation."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from qdk_chemistry.algorithms.circuit_mapper.unitary_synthesis_mapper import (
    BlockSparseUnitarySynthesisMapper,
    DenseUnitarySynthesisMapper,
)
from qdk_chemistry.data import (
    AlgorithmRef,
    Configuration,
    MPSContainer,
    MPSSite,
    Settings,
    UnitaryMatrixContainer,
    UnitaryRepresentation,
    Wavefunction,
)
from qdk_chemistry.data.circuit import Circuit, CircuitMetadata, QsharpFactoryData
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .state_preparation import StatePreparation

if TYPE_CHECKING:
    from collections.abc import Callable

__all__: list[str] = ["MatrixProductStatePreparation", "MatrixProductStatePreparationSettings"]

# Supported physical bases by the number of physical states per site. A site with two states
# is one spinless mode on one qubit; a site with four states is one spatial orbital on two
# qubits, its alpha and beta modes. Each state is compared by its encoding and first mode,
# since MPS sites may pad their states with empty modes and list them in any order.
_PHYSICAL_BASIS_LABELS = {2: ("0", "1"), 4: ("0", "u", "d", "2")}
_PHYSICAL_BASES = {
    2: [(1, Configuration.from_bitstring(state).get_mode_state(0)) for state in _PHYSICAL_BASIS_LABELS[2]],
    4: [(2, Configuration.from_spin_half_string(state).get_mode_state(0)) for state in _PHYSICAL_BASIS_LABELS[4]],
}


class MatrixProductStatePreparationSettings(Settings):
    """Settings for matrix product state preparation."""

    def __init__(self):
        """Initialize the MatrixProductStatePreparationSettings."""
        super().__init__()
        self._set_default(
            "rotation_bit_precision",
            "int",
            10,
            "Number of phase gradient qubits used to encode each rotation angle, from 1 to 30. "
            "With b bits the maximum rounding error is 2π/2^b radians per Ry. "
            "With one bit, Ry can only apply I or -I and cannot transfer amplitude between basis states.",
            (1, 30),
        )
        self._set_default(
            "unitary_synthesis",
            "algorithm_ref",
            AlgorithmRef("circuit_mapper", "unitary_synthesis_dense"),
            "unitary_synthesis_dense or unitary_synthesis_block_sparse circuit mapper that synthesizes "
            "every site isometry. Its num_input_qubits is set per site (the bond register width, "
            "fewer for the last sites), its rotation_bit_precision to this algorithm's, and the dense "
            "mapper's omit_right_factor to True. "
            "Its allocate_phase_gradient is set to False so all sites share this algorithm's phase gradient.",
        )
        self._set_default(
            "allocate_phase_gradient",
            "bool",
            True,
            "Whether to allocate and initialize the phase gradient register internally.",
        )


class MatrixProductStatePreparation(StatePreparation):
    r"""Matrix Product State (MPS) state preparation.

    Implements the MPS state preparation algorithm based on :cite:`Berry2025` and :cite:`Rupprecht2026`,
    which prepares the state one site at a time. The last sites hold the virtual bond until they are prepared.
    Site zero is loaded as an initial state, and every later site is applied as an isometry from its
    left bond, held in the bond register, to its physical state and right bond. The nested
    ``unitary_synthesis`` circuit mapper synthesizes each isometry.

    The input must be a real, right-canonical MPS. Its orthogonality center, if set, must be zero.
    Each site may list its physical states in any order.
    Its amplitudes multiply creation operators in chain order, with alpha before beta
    within each doubly occupied site. The circuit supplies the sign of the permutation
    into Jordan-Wigner order. For spatial orbitals (``'0', 'u', 'd', '2'``), all alpha
    modes precede all beta modes. Sites with the basis ``('0', '1')`` are spinless fermionic
    modes on one qubit each. A qubit spin chain has no such signs, so prepare it in identity
    site order, where the circuit applies none.

    The Q# operation is forward-only. Use iterative or unary phase estimation rather than
    standard phase estimation or amplitude amplification, which require an adjoint.
    """

    def __init__(self):
        """Initialize the matrix product state preparation algorithm."""
        super().__init__()
        self._settings = MatrixProductStatePreparationSettings()

    def name(self) -> str:
        """Return the algorithm name.

        Returns:
            str: The name ``"matrix_product_state"``

        """
        return "matrix_product_state"

    def _generate_preparation_data(self, mps: MPSContainer) -> tuple[dict[str, Any], list[Callable[..., Any]]]:
        """Synthesize the site isometries with the nested ``unitary_synthesis`` circuit mapper.

        Args:
            mps: Real MPS container with the same supported physical basis on every site.
                Its validated site-to-orbital order is preserved.

        Returns:
            The fields of the Q# ``MPSParams`` struct and the site operations in chain order.

        Raises:
            TypeError: If the ``unitary_synthesis`` setting does not refer to a dense or block-sparse
                unitary synthesis mapper.
            ValueError: If the physical basis is unsupported, the MPS is complex,
                the initial state has zero norm, or a synthesized site is not isometric.

        """
        if mps.is_complex():
            raise ValueError("MPS state preparation currently supports only real-valued MPS tensors.")
        mps_sites = mps.sites()
        dimensions = {site.physical_dimension() for site in mps_sites}
        if len(dimensions) > 1:
            raise ValueError("MPS state preparation requires the same physical dimension on every site.")
        (dimension,) = dimensions
        if dimension not in _PHYSICAL_BASES:
            raise ValueError("MPS state preparation requires two or four physical states per site.")
        # physical_orders[site][p] is the index of supported state p in the site's physical basis.
        physical_orders = []
        for site in mps_sites:
            states = [(state.bits_per_mode(), state.get_mode_state(0)) for state in site.physical_basis()]
            if any(state not in states for state in _PHYSICAL_BASES[dimension]):
                labels = ", ".join(f"'{label}'" for label in _PHYSICAL_BASIS_LABELS[dimension])
                raise ValueError(f"MPS state preparation requires the physical basis ({labels}) in any order.")
            physical_orders.append([states.index(state) for state in _PHYSICAL_BASES[dimension]])
        qubits_per_site = (dimension - 1).bit_length()
        bond_bits = (mps.max_bond_dimension() - 1).bit_length()
        full_width_mapper = self._create_site_mapper(bond_bits)

        # Sites are synthesized from the last one so that each dense right factor V, which the
        # circuit of its site leaves out, can be absorbed into the right bond of the site before.
        site_ops = []
        right_factor: np.ndarray | None = None
        # A right-canonical site's left bond fits in its physical qubits plus its right bond.
        # Working backwards, grow the register from zero up to the largest bond width.
        right_bits = 0
        for index in range(len(mps_sites) - 1, 0, -1):
            left_bits = min(bond_bits, right_bits + qubits_per_site)
            # run() locks the settings. Each narrower width occurs only once at the end of the chain.
            mapper = full_width_mapper if left_bits == bond_bits else self._create_site_mapper(left_bits)
            if isinstance(mapper, BlockSparseUnitarySynthesisMapper):
                matrix: np.ndarray | sparse.csc_array = self._sparse_site_isometry(
                    mps_sites[index], 1 << right_bits, physical_orders[index]
                )
            else:
                isometry = self._site_isometry(mps_sites[index], 1 << right_bits, physical_orders[index])
                if right_factor is not None:
                    bond = right_factor.shape[0]
                    isometry[:, :bond] = right_factor @ isometry[:, :bond]
                matrix = isometry.reshape(-1, isometry.shape[2])
            try:
                container = UnitaryMatrixContainer(matrix)
            except ValueError as error:
                raise ValueError(
                    f"MPS state preparation requires isometric sites; site {index} is not: {error}"
                ) from error
            circuit, right_factor = mapper.run(UnitaryRepresentation(container))
            op = circuit._qsharp_op  # noqa: SLF001
            if op is None:
                raise RuntimeError(f"MPS state preparation requires a Q# operation for site {index}.")
            site_ops.append(op)
            right_bits = left_bits
        site_ops.reverse()

        # With a left bond of dimension one the packed matrix is (physical, right). Dividing by the largest
        # amplitude before absorbing V keeps the check, the product and the norm independent of the overall scale.
        first_site = np.asarray(mps_sites[0].to_dense())[physical_orders[0]]
        scale = np.max(np.abs(first_site))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("MPS initial state must contain finite amplitudes with nonzero norm.")
        first_site = first_site / scale
        if right_factor is not None:
            first_site = first_site @ right_factor.T
        # Site zero's right bond only needs the low qubits of the bond register, so the initial state
        # is indexed by physical * initial_bond_dim + bond.
        initial_bond_dim = 1 << (first_site.shape[1] - 1).bit_length()
        padded = np.zeros((first_site.shape[0], initial_bond_dim))
        padded[:, : first_site.shape[1]] = first_site
        vector = padded.reshape(-1)

        # Site zero is the initial state, and each following site is a synthesized isometry.
        params = {
            "initialStateVec": (vector / np.linalg.norm(vector)).tolist(),
            "numSites": mps.num_sites(),
            "numQubitsPerSite": qubits_per_site,
            "siteToOrbitalOrder": mps.site_to_orbital_order(),
            "rotationBitPrecision": self._settings.get("rotation_bit_precision"),
            "numBondQubits": bond_bits,
        }
        return params, site_ops

    def _run_impl(self, wavefunction: Wavefunction) -> Circuit:
        """Return a circuit to prepare an MPS state.

        Args:
            wavefunction: The wavefunction to prepare.

        Returns:
            A Circuit object implementing the MPS state preparation.

        Raises:
            TypeError: If wavefunction is not an MPSContainer instance, or the ``unitary_synthesis``
                setting does not refer to a dense or block-sparse unitary synthesis mapper.
            ValueError: If the MPS is complex, has a nonzero orthogonality center, has a
                non-isometric site after site zero, or does not use one of the ``('0', '1')`` and
                ``('0', 'u', 'd', '2')`` physical bases, in any order, on every site.

        """
        container = wavefunction.get_container()
        if not isinstance(container, MPSContainer):
            raise TypeError(f"MatrixProductStatePreparation requires an MPSContainer, got {type(container)}.")
        # The center is optional and unverified, so only a set center must be zero. The isometry check
        # enforces right-canonical sites.
        center = container.orthogonality_center()
        if center is not None and center != 0:
            raise ValueError(f"MPS state preparation requires a right-canonical MPS with center zero, got {center}.")

        params, site_ops = self._generate_preparation_data(container)
        module = QSHARP_UTILS.MPSStatePrep
        if self._settings.get("allocate_phase_gradient"):
            qsharp_op = module.MakeMPSOp(params, site_ops)
            num_gradient_ancillas = 0
        else:
            # The caller prepares the trailing phase gradient and keeps it for reuse.
            qsharp_op = module.MakeMPSOpWithPhaseGradient(params, site_ops)
            num_gradient_ancillas = params["rotationBitPrecision"]
        # An exported circuit has no caller to own the gradient, so it always allocates its own.
        return Circuit(
            qsharp_factory=QsharpFactoryData(
                program=module.MakeMPSCircuit, parameter={"params": params, "siteOps": site_ops}
            ),
            qsharp_op=qsharp_op,
            encoding="jordan-wigner",
            num_qubits=params["numQubitsPerSite"] * params["numSites"] + num_gradient_ancillas,
            metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_ancillas),
        )

    def _create_site_mapper(self, input_bits: int) -> DenseUnitarySynthesisMapper | BlockSparseUnitarySynthesisMapper:
        """Configure a nested mapper for one bond width and the shared phase gradient.

        Raises:
            TypeError: If the ``unitary_synthesis`` setting does not refer to a dense or block-sparse
                unitary synthesis mapper.

        """
        mapper = self._create_nested("unitary_synthesis")
        if isinstance(mapper, DenseUnitarySynthesisMapper):
            mapper.settings().update("omit_right_factor", True)
        elif not isinstance(mapper, BlockSparseUnitarySynthesisMapper):
            raise TypeError(
                "MPS state preparation requires the unitary_synthesis_dense or unitary_synthesis_block_sparse "
                f"circuit mapper, got {mapper.type_name()} '{mapper.name()}'."
            )
        mapper.settings().update("num_input_qubits", input_bits)
        mapper.settings().update("allocate_phase_gradient", False)
        mapper.settings().update("rotation_bit_precision", self._settings.get("rotation_bit_precision"))
        return mapper

    @staticmethod
    def _site_isometry(site: MPSSite, ancilla_dim: int, physical_order: list[int]) -> np.ndarray:
        """Return ``isometry[p, b, a]`` = A^p_{ab}, zero-padded to ``ancilla_dim`` right bond states.

        Reshaped to ``(physical * ancilla_dim, left)``, row ``p * ancilla_dim + b`` is site
        qubit state ``p`` and bond register state ``b``, and column ``a`` is the left bond state.
        ``physical_order[p]`` is the index of supported state ``p`` in the site's physical basis.
        """
        left, physical, right = site.shape()
        tensor = np.asarray(site.to_dense()).reshape(left, physical, right)
        isometry = np.zeros((physical, ancilla_dim, left))
        isometry[:, :right] = tensor.transpose(1, 2, 0)[physical_order]
        return isometry

    @staticmethod
    def _sparse_site_isometry(site: MPSSite, ancilla_dim: int, physical_order: list[int]) -> sparse.csc_array:
        """Return :meth:`_site_isometry` reshaped to ``(physical * ancilla_dim, left)`` as a sparse matrix.

        The symmetry blocks of the site are scattered straight into the matrix, so neither the dense
        site nor the padded isometry is formed.
        """
        tensor = site.tensor()
        extents = tensor.extents()
        offsets = []
        for order, slot_extents in zip(site.sector_orders(), extents, strict=True):
            starts = np.cumsum([0] + [slot_extents[label] for label in order[:-1]])
            offsets.append(dict(zip(order, starts.tolist(), strict=True)))
        qubit_state = np.argsort(physical_order)
        rows, columns, values = [np.empty(0, dtype=int)], [np.empty(0, dtype=int)], [np.empty(0)]
        for labels, block in tensor.blocks():
            shape = tuple(extents[slot][label] for slot, label in enumerate(labels))
            values_3d = np.asarray(block).reshape(shape)
            left, physical, right = np.nonzero(values_3d)
            left_label, physical_label, right_label = labels
            physical_state = qubit_state[offsets[1][physical_label] + physical]
            rows.append(physical_state * ancilla_dim + offsets[2][right_label] + right)
            columns.append(offsets[0][left_label] + left)
            values.append(values_3d[left, physical, right])
        return sparse.csc_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(site.physical_dimension() * ancilla_dim, site.left_bond_dimension()),
        )
