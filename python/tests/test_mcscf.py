"""Tests for MCSCF functionality."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import numpy as np
import pytest

from qdk_chemistry import algorithms as alg
from qdk_chemistry.constants import ANGSTROM_TO_BOHR
from qdk_chemistry.data import AlgorithmRef, Structure

from .reference_tolerances import float_comparison_relative_tolerance, mcscf_energy_tolerance

# Check if PySCF is available and import the plugin
try:
    import pyscf  # noqa: F401

    import qdk_chemistry.plugins.pyscf as pyscf_plugin

    pyscf_plugin.load()

    PYSCF_AVAILABLE = True
except ImportError:
    PYSCF_AVAILABLE = False


def create_n2_structure():
    """Create a nitrogen molecule structure."""
    symbols = ["N", "N"]
    coords = np.array([[0.0, 0.0, 2.0 * ANGSTROM_TO_BOHR], [0.0, 0.0, 0.0]])
    return Structure(symbols, coords)


def create_o2_structure():
    """Create an oxygen molecule structure."""
    symbols = ["O", "O"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.208 * ANGSTROM_TO_BOHR]])
    return Structure(symbols, coords)


@pytest.mark.skipif(not PYSCF_AVAILABLE, reason="PySCF not available")
class TestMCSCF:
    """Test class MCSCF functionality."""

    def test_n2_6_6_ccpvdz_casscf(self):
        """Test PySCF MCSCF for n2 with cc-pvdz basis and CAS(6,6)."""
        # Create N2 structure
        n2 = create_n2_structure()

        # Perform SCF calculation with QDK
        scf_solver = alg.create("scf_solver")
        _, wavefunction = scf_solver.run(n2, 0, 1, "cc-pvdz")

        # Select active space
        valence_selector = alg.create("active_space_selector", "qdk_valence")
        valence_selector.settings().set("num_active_electrons", 6)
        valence_selector.settings().set("num_active_orbitals", 6)
        active_orbitals_sd = valence_selector.run(wavefunction)

        # Calculate with QDK/MACIS
        mcscf = alg.create("multi_configuration_scf", "pyscf")
        mcscf.settings().set(
            "multi_configuration_calculator",
            AlgorithmRef("multi_configuration_calculator", "macis_cas"),
        )
        mcscf_energy, _ = mcscf.run(active_orbitals_sd.get_orbitals(), 3, 3)

        assert np.isclose(
            mcscf_energy, -108.78966139913287, rtol=float_comparison_relative_tolerance, atol=mcscf_energy_tolerance
        )

    def test_o2_6_6_ccpvdz_casscf_triplet(self):
        """Test PySCF MCSCF for o2 with cc-pvdz basis and CAS(6,6)."""
        # Create O2 structure
        o2 = create_o2_structure()

        # Perform SCF calculation with PySCF
        scf_solver = alg.create("scf_solver", "pyscf")
        scf_solver.settings().set("scf_type", "restricted")
        _, wavefunction = scf_solver.run(o2, 0, 3, "cc-pvdz")

        # Select active space: 6 orbitals, 6 electrons
        valence_selector = alg.create("active_space_selector", "qdk_valence")
        valence_selector.settings().set("num_active_electrons", 6)
        valence_selector.settings().set("num_active_orbitals", 6)
        active_orbitals_sd = valence_selector.run(wavefunction)

        # Calculate with QDK/MACIS
        mcscf = alg.create("multi_configuration_scf", "pyscf")
        mcscf.settings().set(
            "multi_configuration_calculator",
            AlgorithmRef("multi_configuration_calculator", "macis_cas", ci_residual_tolerance=1e-10),
        )
        mcscf_energy, _ = mcscf.run(active_orbitals_sd.get_orbitals(), 4, 2)

        assert np.isclose(
            mcscf_energy, -149.68131616317658, rtol=float_comparison_relative_tolerance, atol=mcscf_energy_tolerance
        )

    def test_o2_6_6_ccpvdz_casscf_triplet_from_singlet_reference(self):
        """Test PySCF MCSCF for o2 with cc-pvdz basis and CAS(6,6)."""
        # Create O2 structure
        o2 = create_o2_structure()

        # Perform SCF calculation with PySCF
        scf_solver = alg.create("scf_solver", "pyscf")
        scf_solver.settings().set("scf_type", "restricted")
        _, wavefunction = scf_solver.run(o2, 0, 1, "cc-pvdz")

        # Select active space: 6 orbitals, 6 electrons
        valence_selector = alg.create("active_space_selector", "qdk_valence")
        valence_selector.settings().set("num_active_electrons", 6)
        valence_selector.settings().set("num_active_orbitals", 6)
        active_orbitals_sd = valence_selector.run(wavefunction)

        # Calculate with QDK/MACIS
        mcscf = alg.create("multi_configuration_scf", "pyscf")
        mcscf.settings().set(
            "multi_configuration_calculator",
            AlgorithmRef("multi_configuration_calculator", "macis_cas", ci_residual_tolerance=1e-10),
        )
        mcscf_energy, _ = mcscf.run(active_orbitals_sd.get_orbitals(), 4, 2)
        assert np.isclose(
            mcscf_energy, -149.66609611683617, rtol=float_comparison_relative_tolerance, atol=mcscf_energy_tolerance
        )
