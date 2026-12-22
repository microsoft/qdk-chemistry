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
from qdk_chemistry.data._spin_channels import spin_channel_indices
from qdk_chemistry.data.circuit import Circuit, CircuitMetadata, QsharpFactoryData
from qdk_chemistry.data.symmetry import (
    AxisName,
    ParticleNumberValue,
    SymmetryBlockedTensorRank3,
    SymmetryLabel,
    TotalSpinValue,
    axes,
)
from qdk_chemistry.utils.qsharp import QSHARP_UTILS

from .state_preparation import StatePreparation

if TYPE_CHECKING:
    from collections.abc import Callable

__all__: list[str] = ["MatrixProductStatePreparation"]

_DESCRIPTION = "MPS state preparation"

# Supported physical bases by the number of physical states per site. A site with two states
# is one spinless mode on one qubit; a site with four states is one spatial orbital on two
# qubits, its alpha and beta modes. Each state is compared by its encoding and first mode,
# since MPS sites may pad their states with empty modes.
_PHYSICAL_BASIS_LABELS = {2: ("0", "1"), 4: ("0", "u", "d", "2")}
_PHYSICAL_BASES = {
    2: [(1, Configuration.from_bitstring(state).get_mode_state(0)) for state in _PHYSICAL_BASIS_LABELS[2]],
    4: [(2, Configuration.from_spin_half_string(state).get_mode_state(0)) for state in _PHYSICAL_BASIS_LABELS[4]],
}

# (N_P, 2S_P, 2S_R - 2S_L) -> channel code with alpha in bit zero (Hennefarth et al., Def. C.1).
_CHANNEL_CODES = {(0, 0, 0): 0b00, (2, 0, 0): 0b11, (1, 1, 1): 0b01, (1, 1, -1): 0b10}


def _multiplet(label: SymmetryLabel) -> tuple[int, int]:
    """Read the particle number and twice the total spin of a reduced sector."""
    if label.has(AxisName.ParticleNumber) and label.has(AxisName.TotalSpin) and not label.has(AxisName.Spin):
        number, spin = label.get(AxisName.ParticleNumber), label.get(AxisName.TotalSpin)
        if isinstance(number, ParticleNumberValue) and isinstance(spin, TotalSpinValue):
            return number.value(), spin.value()
    raise ValueError("Spin-adapted MPS preparation requires (particle number, total spin) sector labels.")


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
            "With one bit, Ry can only apply I or -I and cannot transfer amplitude between basis states.",
            (1, 30),
        )
        self._set_default(
            "unitary_synthesis",
            "algorithm_ref",
            AlgorithmRef("circuit_mapper", "unitary_synthesis_dense"),
            "unitary_synthesis_dense or unitary_synthesis_block_sparse circuit mapper that synthesizes "
            "every site isometry. Its num_input_qubits is set to the bond register width, its "
            "rotation_bit_precision to this algorithm's, and the dense mapper omits the right factor only "
            "for determinant inputs. "
            "Its allocate_phase_gradient is set to False, as all sites share this algorithm's phase gradient.",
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

    A determinant input must be a real, right-canonical MPS with orthogonality center zero.
    Its amplitudes multiply creation operators in chain order, with alpha before beta
    within each doubly occupied site. The circuit supplies the sign of the permutation
    into Jordan-Wigner order. For spatial orbitals (``'0', 'u', 'd', '2'``), all alpha
    modes precede all beta modes. Spinless sites (``'0', '1'``) use one qubit per mode.

    For real U(1) x SU(2) reduced tensors :cite:`Hennefarth2026`, the center is on the last site.
    Both mappers load the fusion channels from right to left, then Clebsch-Gordan rotations restore the
    spin projections in the same orbital layout. The target is :math:`M_S = (N_\alpha-N_\beta)/2` when
    spin-resolved counts are supplied, otherwise :math:`M_S = S`.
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

    def _generate_preparation_data(self, mps: MPSContainer) -> tuple[list[Callable], dict[str, Any]]:
        """Synthesize the site isometries with the nested ``unitary_synthesis`` circuit mapper.

        Args:
            mps: Real MPS container with the same supported physical basis on every site.
                Its validated site-to-orbital order is preserved.

        Returns:
            The adjointable site operations and the fields of the Q# ``MPSParams`` struct.

        Raises:
            TypeError: If the ``unitary_synthesis`` setting does not refer to a dense or block-sparse
                unitary synthesis mapper.
            ValueError: If the physical basis is unsupported, the MPS is complex,
                the initial state has zero norm, or a synthesized site is not isometric.

        """
        if mps.is_complex():
            raise ValueError(f"{_DESCRIPTION} currently supports only real-valued MPS tensors.")
        mps_sites = mps.sites()
        spin_adapted = mps_sites[0].physical_sector_order()[0].has(AxisName.TotalSpin)
        spin_bits = two_projection = 0
        if spin_adapted:
            orbitals = mps.get_orbitals()
            active = orbitals.active_indices()
            if not orbitals.is_restricted() or not np.array_equal(
                spin_channel_indices(active, axes.alpha()), spin_channel_indices(active, axes.beta())
            ):
                raise ValueError("Spin-adapted MPS preparation requires a common alpha and beta active orbital basis.")
            if mps.orthogonality_center() != len(mps_sites) - 1:
                raise ValueError(
                    "Spin-adapted MPS preparation requires a left-canonical MPS with center on the last site."
                )
            if _multiplet(mps_sites[0].left_sector_order()[0]) != (0, 0):
                raise ValueError("Spin-adapted MPS preparation requires a vacuum left boundary.")
            num_particles, two_spin = _multiplet(mps_sites[-1].right_sector_order()[0])
            two_projection = two_spin
            if mps.has_active_num_particles():
                counts = mps.active_num_particles()
                if counts.symmetries()[0].has_axis(AxisName.Spin):
                    alpha = counts.value(SymmetryLabel([axes.alpha()]))
                    beta = counts.value(SymmetryLabel([axes.beta()]))
                    total = alpha + beta
                    two_projection = alpha - beta
                else:
                    total = counts.value(SymmetryLabel([]))
                if total != num_particles:
                    raise ValueError(
                        f"Active particle count {total} does not match the MPS boundary N = {num_particles}."
                    )
                if abs(two_projection) > two_spin or (two_spin - two_projection) % 2:
                    raise ValueError(f"Cannot prepare 2M_S = {two_projection} for 2S = {two_spin}.")
            max_spin = max(_multiplet(label)[1] for site in mps_sites for label in site.right_sector_order())
            spin_bits = max(1, max_spin.bit_length())
            mps_sites = list(reversed(mps_sites))
        elif mps.orthogonality_center() != 0:
            raise ValueError(f"{_DESCRIPTION} requires a right-canonical MPS with center zero.")

        dimensions = {site.physical_dimension() for site in mps_sites}
        if len(dimensions) > 1:
            raise ValueError("MPS state preparation requires the same physical dimension on every site.")
        (dimension,) = dimensions
        if spin_adapted:
            if any(
                [_multiplet(label) for label in site.physical_sector_order()] != [(0, 0), (1, 1), (2, 0)]
                for site in mps_sites
            ):
                raise ValueError(
                    "Spin-adapted MPS preparation requires the empty, singly and doubly occupied multiplets."
                )
        elif dimension not in _PHYSICAL_BASES:
            raise ValueError("MPS state preparation requires two or four physical states per site.")
        elif any(
            [(state.bits_per_mode(), state.get_mode_state(0)) for state in site.physical_basis()]
            != _PHYSICAL_BASES[dimension]
            for site in mps_sites
        ):
            labels = ", ".join(f"'{label}'" for label in _PHYSICAL_BASIS_LABELS[dimension])
            raise ValueError(f"MPS state preparation requires physical basis ordering ({labels}).")
        qubits_per_site = (dimension - 1).bit_length()
        bond_bits = (mps.max_bond_dimension() - 1).bit_length()
        mapper = self._create_site_mapper(spin_adapted, min(bond_bits, qubits_per_site))

        # Sites are synthesized from the last one so that each dense right factor V, which the
        # circuit of its site leaves out, can be absorbed into the right bond of the site before.
        site_operations: list[Callable] = []
        right_factor: np.ndarray | None = None
        # A right-canonical site's left bond fits in its physical qubits plus its right bond.
        # Working backwards, grow the register from zero up to the largest bond width.
        right_bits = 0
        for index in range(len(mps_sites) - 1, 0, -1):
            left_bits = min(bond_bits, right_bits + qubits_per_site)
            # run() locks the settings. Reuse the mapper while the input width stays fixed.
            if left_bits != mapper.settings().get("num_input_qubits"):
                mapper = self._create_site_mapper(spin_adapted, left_bits)
            if spin_adapted or isinstance(mapper, BlockSparseUnitarySynthesisMapper):
                matrix: np.ndarray | sparse.csc_array = self._sparse_site_isometry(
                    mps_sites[index], 1 << right_bits, spin_adapted=spin_adapted
                )
            else:
                isometry = self._site_isometry(mps_sites[index], 1 << right_bits)
                if right_factor is not None:
                    bond = right_factor.shape[0]
                    isometry[:, :bond] = right_factor @ isometry[:, :bond]
                matrix = isometry.reshape(-1, isometry.shape[2])
            try:
                container = UnitaryMatrixContainer(matrix)
            except ValueError as error:
                site_index = len(mps_sites) - 1 - index if spin_adapted else index
                raise ValueError(
                    f"{_DESCRIPTION} requires isometric sites; site {site_index} is not: {error}"
                ) from error
            unitary = UnitaryRepresentation(container)
            if hasattr(mapper, "synthesize"):
                # The MPS parent still exposes the omitted factor only through synthesize().
                synthesis = mapper.synthesize(unitary)
                right_factor = synthesis.pop("rightFactor", None)
                if spin_adapted or left_bits == right_bits + qubits_per_site:
                    right_factor = None
                module = QSHARP_UTILS.IsometrySynthesis
                prefix = "DenseIsometry" if isinstance(mapper, DenseUnitarySynthesisMapper) else "SparseIsometry"
                data = getattr(module, f"{prefix}Synthesis")(**synthesis)
                operation = getattr(module, f"Make{prefix}OpWithPhaseGradient")(data)
            else:
                circuit, right_factor = mapper.run(unitary)
                operation = circuit._qsharp_op  # noqa: SLF001
            site_operations.append(operation)
            right_bits = left_bits
        site_operations.reverse()

        # With a left bond of dimension one the packed matrix is (physical, right). Dividing by the largest
        # amplitude before absorbing V keeps the check, the product and the norm independent of the overall scale.
        if spin_adapted:
            first_site = (
                self._sparse_site_isometry(mps_sites[0], mps_sites[0].left_bond_dimension(), spin_adapted=True)
                .toarray()
                .reshape(4, -1)
            )
        else:
            first_site = np.asarray(mps_sites[0].to_dense())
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
        return site_operations, {
            "initialStateVec": (vector / np.linalg.norm(vector)).tolist(),
            "numSites": mps.num_sites(),
            "numQubitsPerSite": qubits_per_site,
            "siteToOrbitalOrder": mps.site_to_orbital_order(),
            "rotationBitPrecision": self._settings.get("rotation_bit_precision"),
            "numBondQubits": bond_bits,
            "spinBits": spin_bits,
            "twoProjection": two_projection,
            "maxSwapBits": mapper.settings().get("max_swap_address_bits"),
        }

    def _run_impl(self, wavefunction: Wavefunction) -> Circuit:
        """Return a circuit to prepare an MPS state.

        Args:
            wavefunction: The wavefunction to prepare.

        Returns:
            A Circuit object implementing the MPS state preparation.

        Raises:
            TypeError: If wavefunction is not an MPSContainer instance, or the ``unitary_synthesis``
                setting does not refer to a dense or block-sparse unitary synthesis mapper.
            ValueError: If the MPS is complex or has an incompatible center, symmetry or physical basis.

        """
        container = wavefunction.get_container()
        if not isinstance(container, MPSContainer):
            raise TypeError(f"MatrixProductStatePreparation requires an MPSContainer, got {type(container)}.")
        site_operations, params = self._generate_preparation_data(container)
        # The MPS circuits are Adaptive-only; the default shared context targets Adaptive_RIF.
        module = QSHARP_UTILS.MPSStatePrep
        qsharp_params = module.MPSParams(**params)
        shared_gradient = not self._settings.get("allocate_phase_gradient")
        qsharp_op = module.MakeMPSOp(qsharp_params, site_operations, shared_gradient)
        num_gradient_ancillas = params["rotationBitPrecision"] if shared_gradient else 0
        # An exported circuit has no caller to own the gradient, so it always allocates its own.
        return Circuit(
            qsharp_factory=QsharpFactoryData(
                program=module.MakeMPSCircuit, parameter={"params": params, "siteOperations": site_operations}
            ),
            qsharp_op=qsharp_op,
            encoding="jordan-wigner",
            num_qubits=params["numQubitsPerSite"] * params["numSites"] + num_gradient_ancillas,
            metadata=CircuitMetadata(num_phase_gradient_ancillas=num_gradient_ancillas),
        )

    def _create_site_mapper(
        self, spin_adapted: bool, input_bits: int
    ) -> DenseUnitarySynthesisMapper | BlockSparseUnitarySynthesisMapper:
        """Configure the nested site mapper to use the MPS phase gradient.

        Raises:
            TypeError: If the ``unitary_synthesis`` setting does not refer to a dense or block-sparse
                unitary synthesis mapper.

        """
        mapper = self._create_nested("unitary_synthesis")
        if isinstance(mapper, DenseUnitarySynthesisMapper):
            mapper.settings().update("omit_right_factor", not spin_adapted)
        elif not isinstance(mapper, BlockSparseUnitarySynthesisMapper):
            raise TypeError(
                f"{_DESCRIPTION} requires the unitary_synthesis_dense or unitary_synthesis_block_sparse "
                f"circuit mapper, got {mapper.type_name()} '{mapper.name()}'."
            )
        mapper.settings().update("rotation_bit_precision", self._settings.get("rotation_bit_precision"))
        mapper.settings().update("num_input_qubits", input_bits)
        mapper.settings().update("allocate_phase_gradient", False)
        return mapper

    @staticmethod
    def _site_isometry(site: MPSSite, ancilla_dim: int) -> np.ndarray:
        """Return ``isometry[p, b, a]`` = A^p_{ab}, zero-padded to ``ancilla_dim`` right bond states.

        Reshaped to ``(physical * ancilla_dim, left)``, row ``p * ancilla_dim + b`` is site
        qubit state ``p`` and bond register state ``b``, and column ``a`` is the left bond state.
        """
        left, physical, right = site.shape()
        tensor = np.asarray(site.to_dense()).reshape(left, physical, right)
        isometry = np.zeros((physical, ancilla_dim, left))
        isometry[:, :right] = tensor.transpose(1, 2, 0)
        return isometry

    @staticmethod
    def _sparse_site_isometry(site: MPSSite, ancilla_dim: int, *, spin_adapted: bool = False) -> sparse.csc_array:
        """Scatter a determinant site or a reverse-direction reduced site into its isometry.

        The reduced map sends a right multiplet to a left multiplet and the two-bit channel code,
        combining the R and F stages of Def. C.2 without expanding the magnetic projections.
        """
        tensor = site.tensor()
        if not isinstance(tensor, SymmetryBlockedTensorRank3):
            raise ValueError(f"{_DESCRIPTION} requires a real rank-three tensor.")
        extents = tensor.extents()
        offsets = []
        for order, slot_extents in zip(site.sector_orders(), extents, strict=True):
            starts = np.cumsum([0] + [slot_extents[label] for label in order[:-1]])
            offsets.append(dict(zip(order, starts.tolist(), strict=True)))
        rows, columns, values = [np.empty(0, dtype=int)], [np.empty(0, dtype=int)], [np.empty(0)]
        for labels, block in tensor.blocks():
            shape = tuple(extents[slot][label] for slot, label in enumerate(labels))
            values_3d = np.asarray(block).reshape(shape)
            left, physical, right = np.nonzero(values_3d)
            left_label, physical_label, right_label = labels
            if spin_adapted:
                n_l, s_l = _multiplet(left_label)
                n_p, s_p = _multiplet(physical_label)
                n_r, s_r = _multiplet(right_label)
                code = _CHANNEL_CODES.get((n_p, s_p, s_r - s_l))
                if n_l + n_p != n_r or code is None:
                    if left.size:
                        raise ValueError("Nonzero MPS block violates particle-number or total-spin fusion.")
                    continue
                rows.append(code * ancilla_dim + offsets[0][left_label] + left)
                columns.append(offsets[2][right_label] + right)
            else:
                rows.append((offsets[1][physical_label] + physical) * ancilla_dim + offsets[2][right_label] + right)
                columns.append(offsets[0][left_label] + left)
            values.append(values_3d[left, physical, right])
        shape = (
            (4 * ancilla_dim, site.right_bond_dimension())
            if spin_adapted
            else (site.physical_dimension() * ancilla_dim, site.left_bond_dimension())
        )
        return sparse.csc_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=shape,
        )
