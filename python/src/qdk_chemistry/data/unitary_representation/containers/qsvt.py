"""Description of a coherent real-polynomial transform of a Pauli block encoding."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from collections.abc import Sequence
from math import isfinite
from typing import Any, ClassVar

import h5py
import numpy as np

from qdk_chemistry.data._hashing import _hash_array, _hash_float, _hash_str

from .base import UnitaryContainer
from .block_encoding import LCUContainer

__all__ = ["QSVTContainer"]


class QSVTContainer(UnitaryContainer):
    r"""Unitary whose zero flag and block-ancilla block encodes :math:`p_\Phi(H_{\rm retained}/\alpha)`.

    The mapper determines the actual ancilla layout and PREPARE precision. The phases are in
    radians in application order, not a phase-estimation result or a polynomial error bound.
    """

    _serialization_version = "0.1.0"
    convention: ClassVar[str] = "qdk_projector_real_v1"

    def __init__(self, block_encoding: LCUContainer, input_scale: float, phases: Sequence[float] | np.ndarray) -> None:
        """Store the plain encoding, its retained coefficient one-norm, and an immutable phase sequence."""
        if not isinstance(block_encoding, LCUContainer) or block_encoding.power != 1:
            raise ValueError("QSVT requires a plain unit-power Pauli LCU block encoding.")
        if not isfinite(input_scale) or input_scale <= 0:
            raise ValueError("QSVT input_scale must be positive and finite.")
        angles = np.asarray(phases)
        if angles.ndim != 1 or not angles.size or angles.dtype.kind not in "iuf" or not np.isfinite(angles).all():
            raise ValueError(
                "QSVT phases must be a nonempty one-dimensional sequence of finite real angles in radians."
            )
        self.block_encoding = block_encoding
        self.input_scale = float(input_scale)
        self.phases = tuple(map(float, angles))
        super().__init__()

    @staticmethod
    def data_type_name() -> str:
        """Return the QSVT container's wire-format identifier."""
        return "qsvt_container"

    @property
    def type(self) -> str:
        """Return the container tag used by UnitaryRepresentation."""
        return "qsvt"

    @property
    def num_queries(self) -> int:
        """Number of forward and adjoint block-encoding calls combined."""
        return len(self.phases) - 1

    @property
    def num_system_qubits(self) -> int:
        """Width of the transformed operator's system register."""
        return self.block_encoding.num_system_qubits

    @property
    def num_qubits(self) -> int:
        """Structural width including the extraction flag, before mapper-specific work registers."""
        return self.block_encoding.num_qubits + 1

    def get_summary(self) -> str:
        """Summarize the input scale and query count."""
        return f"QSVT: {self.num_queries} block queries, input scale {self.input_scale}, convention {self.convention}"

    def _hash_update(self, hasher) -> None:
        _hash_str(hasher, self.type)
        _hash_str(hasher, self.convention)
        _hash_str(hasher, self.block_encoding.content_hash(truncate_chars=0))
        _hash_float(hasher, self.input_scale)
        _hash_array(hasher, np.asarray(self.phases, dtype=np.float64))

    def to_json(self) -> dict[str, Any]:
        """Serialize the mathematical representation, independently of the chosen mapper."""
        return self._add_json_version(
            {
                "container_type": self.type,
                "convention": self.convention,
                "input_scale": self.input_scale,
                "phases": list(self.phases),
                "block_encoding": self.block_encoding.to_json(),
            }
        )

    @classmethod
    def from_json(cls, json_data: dict[str, Any]) -> "QSVTContainer":
        """Restore the representation without synthesizing phases or renormalizing."""
        cls._validate_json_version(cls._serialization_version, json_data)
        inner = json_data["block_encoding"]
        if inner["container_type"] != "lcu" or json_data["convention"] != cls.convention:
            raise ValueError("Unsupported QSVT block encoding or phase convention.")
        return cls(LCUContainer.from_json(inner), json_data["input_scale"], json_data["phases"])

    def to_hdf5(self, group: h5py.Group) -> None:
        """Write QSVT data with its nested plain LCU in its existing wire format."""
        self._add_hdf5_version(group)
        group.attrs.update(container_type=self.type, convention=self.convention, input_scale=self.input_scale)
        group.create_dataset("phases", data=self.phases)
        self.block_encoding.to_hdf5(group.create_group("block_encoding"))

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> "QSVTContainer":
        """Read the phases, input scale, and nested LCU from HDF5."""
        cls._validate_hdf5_version(cls._serialization_version, group)
        inner = group["block_encoding"]
        if inner.attrs["container_type"] != "lcu" or group.attrs["convention"] != cls.convention:
            raise ValueError("Unsupported QSVT block encoding or phase convention.")
        return cls(LCUContainer.from_hdf5(inner), group.attrs["input_scale"], group["phases"][()])

    def eigenvalue_from_phase(self, phase_fraction: float) -> float:
        """A projected polynomial is not a phase-to-energy map."""
        raise NotImplementedError("QSVT does not define an eigenvalue-phase relationship.")

    def combine(self, other: UnitaryContainer) -> UnitaryContainer:
        """Concatenating two phase lists does not compose their extracted polynomials."""
        raise NotImplementedError("Compose QSVT operations as circuits, not by concatenating their phases.")
