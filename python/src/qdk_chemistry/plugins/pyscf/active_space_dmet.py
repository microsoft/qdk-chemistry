"""PySCF DMET active space selector implementation for qdk_chemistry.

This module provides an interface to the PySCF DMET (Density Matrix Embedding Theory)
method for selecting active spaces in quantum chemistry calculations. The DMET method
automatically constructs molecular active spaces from atomic orbitals.

The module contains:

* :class:`PyscfDMETSettings`: Configuration class for DMET parameters
* :class:`PyscfDMET`: Main active space selector implementing the DMET algorithm
* Registration functions to integrate with the QDK/Chemistry framework

References
----------
>>> from qdk_chemistry.plugins.pyscf.active_space_dmet import PyscfDMET
>>> dmet_selector = PyscfDMET()
>>> dmet_selector.settings().set("ao_labels", ["Fe 3d", "Fe 4d"])
>>> active_orbitals = dmet_selector.run(molecular_orbitals)

"""
#
# Author: Shreya Verma <shrver88@gmail.com>
#

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import re

import numpy as np
from pyscf.mcscf import dmet_cas

from qdk_chemistry.algorithms import ActiveSpaceSelector
from qdk_chemistry.data import Configuration, Orbitals, Settings, StateVectorContainer, Wavefunction
from qdk_chemistry.data.symmetry import spin_index_set
from qdk_chemistry.plugins.pyscf.conversion import orbitals_to_scf
from qdk_chemistry.utils import Logger

__all__ = ["PyscfDMET", "PyscfDMETSettings"]

class PyscfDMETSettings(Settings):
    """Settings for the PySCF DMET Active Space Selector.

    This class manages the configuration parameters for the PySCF DMET, providing a convenient
    interface for setting and getting options.

    Attributes:
        ao_labels (list[str]): The atomic orbital labels to be included in the active space (default = []).
            Supports indexed atom labels (e.g., ``["C1 2pz", "C2 2pz"]``) for selecting specific atoms.
        threshold (float): Entanglement threshold (default=0.05) of DMET bath. If the occupancy of an orbital is less
            than threshold, the orbital is considered as bath orbital. If occ is greater than (1-threshold),
            the orbitals are taken for core determinant.
        canonicalize (bool): Whether to canonicalize the active space orbitals after selection (default = False).
        occ_cutoff (float): Occupation cutoff for determining active orbitals (default = 1e-6).
        orth_method (str): Method for orthogonalization of orbitals (default = 'meta_lowdin'),
            can be one of 'lowdin' and 'meta_lowdin'.

    Examples:
        >>> settings = PyscfDMETSettings()
        >>> settings.get("ao_labels")
        []
        >>> settings.set("ao_labels", ["1s", "2s", "2p"])
        >>> settings.get("ao_labels")
        ['1s', '2s', '2p']

    """

    def __init__(self):
            """Initialize the settings with default values."""
            Logger.trace_entering()
            super().__init__()
            self._set_default("ao_labels", "vector<string>", [])
            self._set_default("threshold", "double", 0.05, limit=(0.0, 1.0))
            self._set_default("canonicalize", "bool", False)
            self._set_default("occ_cutoff", "float", 1e-6)
            self._set_default("orth_method", "string", 'meta_lowdin')

class PyscfDMET(ActiveSpaceSelector):
    """PySCF-DMET-CAS-based Active Space Selector for quantum chemistry calculations.

    This class exposes DMET active space selection using the PySCF library.

    Example:
        >>> dmet = PyscfDMET()
        >>> dmet.settings().set("ao_labels", ["Fe 3d", "Fe 4d"])
        >>> active_orbitals = dmet.run(wavefunction)

    Notes:
        The selection criteria can be customized through the settings object.

    """

    def __init__(self):
            """Initialize the PySCF DMET with default settings."""
            Logger.trace_entering()
            super().__init__()
            self._settings = PyscfDMETSettings()

    def _run_impl(self, wavefunction) -> Wavefunction:
            """Select the active space from the provided wave function.

            Args:
                wavefunction: The wavefunction object containing orbital information.

            Returns:
                Wavefunction: A wavefunction with the DMET-selected active space.
                Orbitals with the active space identified and populated. DMET may
                rotate/canonicalize molecular orbitals and recompute occupations,
                so the returned coefficients/occupations can differ from the
                input. The input orbitals are not modified.

            """
            Logger.trace_entering()

            # Convert QDK/Chemistry -> PySCF SCF object
            orbitals = wavefunction.get_orbitals()
            alpha_occs, beta_occs = wavefunction.get_total_orbital_occupations()
            open_shell = np.any(alpha_occs != beta_occs)
            if orbitals.is_restricted():
                mf = orbitals_to_scf(orbitals, alpha_occs, beta_occs)
                mol = mf.mol
            else:
                raise ValueError("PySCF-QDK/Chemistry DMET Plugin only supports restricted orbitals.")

            ao_labels = self._settings.get("ao_labels")
            threshold = self._settings.get("threshold")
            canonicalize = self._settings.get("canonicalize")
            occ_cutoff = self._settings.get("occ_cutoff")
            orth_method = self._settings.get("orth_method")

            if len(ao_labels) == 0:
                    raise ValueError("No atomic orbital labels provided for DMET selection.")


            ao_indices = []
            for i, label in enumerate(mol.ao_labels()):
                 atom_label, orbital_label = label.split()[1:3]

                 for requested in ao_labels:
                    requested_atom, requested_orbital = requested.split()

                    atom_matches = requested_atom in (
                          atom_label,
                          re.sub(r"\d+", "", atom_label),
                          )
                    orbital_matches = (
                          orbital_label == requested_orbital
                          or orbital_label.startswith(requested_orbital)
                          )

                    if atom_matches and orbital_matches:
                          ao_indices.append(i)
                          break


            if not ao_indices:
                raise ValueError(
                      f"No atomic orbitals matched the requested AO labels: {ao_labels}"
                      )

            norb_act, nelec_act, mo_coeff = dmet_cas.guess_cas(
                mf,
                mf.make_rdm1(),
                ao_indices,
                threshold=threshold,
                canonicalize=canonicalize,
                occ_cutoff=occ_cutoff,
                orth_method=orth_method
                )

            # Extract active indices
            # nelec_act is the number of active electrons (int or tuple of alpha/beta)
            n_active_electrons = sum(nelec_act) if isinstance(nelec_act, tuple | list) else int(nelec_act)
            n_inactive_occ = (mol.nelectron - n_active_electrons) // 2
            active_indices = [n_inactive_occ + i for i in range(norb_act)]
            inactive_indices = list(range(n_inactive_occ))

            nmo = mo_coeff.shape[1]
            active_sbid = spin_index_set(nmo, active_indices, active_indices, equivalent=not open_shell)
            inactive_sbid = spin_index_set(nmo, inactive_indices, inactive_indices, equivalent=not open_shell)

            active_orbitals = Orbitals(
                   mo_coeff,
                    None,
                    orbitals.get_overlap_matrix() if orbitals.has_overlap_matrix() else None,
                    orbitals.get_basis_set(),
                    active_sbid,
                    inactive_sbid,
                    )

            if len(wavefunction.get_active_determinants()) == 1:
                # Construct a reference determinant with the DMET active-electron
                # populations. Do not map occupations using old orbital indices:
                # DMET may rotate or reorder the orbitals.

                if isinstance(nelec_act, tuple | list):
                     nalpha_act, nbeta_act = map(int, nelec_act)
                else:
                     n_active = int(nelec_act)
                     nalpha, nbeta = mol.nelec
                     spin = nalpha - nbeta

                     if (n_active + spin) % 2:
                          raise ValueError(
                               "DMET active electron count is incompatible with "
                               "the input spin populations.")
                     nalpha_act = (n_active + spin) // 2
                     nbeta_act = (n_active - spin) // 2

                if not (
                     0 <= nalpha_act <= norb_act
                     and 0 <= nbeta_act <= norb_act
                     ):
                     raise ValueError(
                          "DMET active electron populations are incompatible "
                          "with the number of active orbitals."
                          )

                n_doubly_occ = min(nalpha_act, nbeta_act)
                nalpha_single = nalpha_act - n_doubly_occ
                nbeta_single = nbeta_act - n_doubly_occ
                n_empty = norb_act - n_doubly_occ - nalpha_single - nbeta_single

                config_str = (
                    "2" * n_doubly_occ
                    + "u" * nalpha_single
                    + "d" * nbeta_single
                    + "0" * n_empty
                    )

                active_config = Configuration.from_spin_half_string(config_str)
                return Wavefunction(
                     StateVectorContainer(active_config, active_orbitals, "electrons")
                     )

            raise NotImplementedError(
                 "PySCF DMET active space selector currently only supports "
                 "single-determinant wavefunctions."
                 )


    def name(self) -> str:
            """Return the name of the active space selector."""
            Logger.trace_entering()
            return "pyscf_dmet"

