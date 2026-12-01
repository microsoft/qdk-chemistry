"""Python API tests for MPS storage and its fermionic sign convention."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import numpy as np
import pytest
import scipy.sparse

from qdk_chemistry import algorithms
from qdk_chemistry.data import (
    CanonicalFourCenterHamiltonianContainer,
    Configuration,
    Hamiltonian,
    ModelOrbitals,
    MPSContainer,
    MPSSite,
    Wavefunction,
)
from qdk_chemistry.data import symmetry as sym

from .reference_tolerances import ci_energy_tolerance

# Default spin-half physical basis; index = n_alpha + 2 * n_beta.
PHYSICAL_STATES = "0ud2"


def make_site(values, physical_basis=()):
    """Wrap an array as one trivial-symmetry block."""
    left, physical, right = values.shape
    product, label = sym.SymmetryProduct([]), sym.SymmetryLabel([])
    tensor_type = sym.SymmetryBlockedTensorRank3Complex if np.iscomplexobj(values) else sym.SymmetryBlockedTensorRank3
    tensor = tensor_type(
        [product] * 3,
        [{label: left}, {label: physical}, {label: right}],
        [((label,) * 3, values.reshape(left * physical, right))],
    )
    return MPSSite(tensor, [label], [label], [label], list(physical_basis))


@pytest.fixture
def site_data():
    """Use reproducible random input rather than a particular physical state."""
    rng = np.random.default_rng(42)
    return [rng.random((1, 4, 3)), rng.random((3, 4, 1))]


def test_construction_and_accessors(site_data):
    """The container retains supplied sites and optional metadata."""
    sites = [make_site(values) for values in site_data]
    orbitals = ModelOrbitals(2)
    counts = sym.SymmetryBlockedScalarCount([sym.SymmetryProduct([])], [((sym.SymmetryLabel([]),), 2)])
    wavefunction = Wavefunction(
        MPSContainer(
            sites,
            orbitals,
            active_num_particles=counts,
            orthogonality_center=1,
            site_to_orbital_order=[1, 0],
        )
    )
    assert "num_sites=2" in repr(wavefunction)
    container = wavefunction.get_container()
    del wavefunction
    assert isinstance(container, MPSContainer)
    assert container.num_sites() == 2
    assert container.max_bond_dimension() == 3
    assert not container.is_complex()
    assert container.orthogonality_center() == 1
    assert container.site_to_orbital_order() == [1, 0]
    assert container.total_num_particles().value(sym.SymmetryLabel([])) == 2
    assert container.active_num_particles().value(sym.SymmetryLabel([])) == 2
    with pytest.raises(RuntimeError, match="Active particle-count is not set"):
        MPSContainer(sites, orbitals).total_num_particles()
    for site, values in zip(container.sites(), site_data, strict=True):
        assert site.shape() == values.shape
        np.testing.assert_array_equal(site.to_dense().reshape(site.shape()), values)


def test_explicit_physical_basis_order(site_data):
    """An explicit physical basis is kept in the given, non-default order."""
    basis = [Configuration.from_spin_half_string(state) for state in ["2", "d", "u", "0"]]
    site = make_site(site_data[0], basis)
    assert site.physical_basis() == basis


@pytest.mark.parametrize("complex_values", [False, True])
def test_serialization(site_data, complex_values, tmp_path):
    """Python JSON and file factories preserve real and complex tensor data."""
    if complex_values:
        rng = np.random.default_rng(43)
        site_data = [values + 1j * rng.random(values.shape) for values in site_data]
    original = Wavefunction(MPSContainer([make_site(values) for values in site_data], ModelOrbitals(2)))
    restored = [Wavefunction.from_json(original.to_json())]
    for extension, format_name in [("json", "json"), ("h5", "hdf5")]:
        path = tmp_path / f"mps.wavefunction.{extension}"
        original.to_file(path, format_name)
        restored.append(Wavefunction.from_file(path, format_name))
    for wavefunction in restored:
        assert wavefunction.content_hash() == original.content_hash()
        container = wavefunction.get_container()
        assert container.is_complex() is complex_values
        for site, values in zip(container.sites(), site_data, strict=True):
            assert site.to_dense().dtype == values.dtype
            np.testing.assert_array_equal(site.to_dense().reshape(site.shape()), values)


@pytest.mark.parametrize("dimension", [2, 4])
def test_numpy_input_and_output_copies(dimension):
    """Strided input and exported arrays do not alias stored data."""
    values = np.random.default_rng(42).random((2, dimension, 3))[:, :, ::-1]
    expected = values.copy()
    site = make_site(values)
    values[:] = 0
    exported = site.to_dense()
    assert exported.shape == (2 * dimension, 3)
    np.testing.assert_array_equal(exported.reshape(site.shape()), expected)
    exported[:] = 1
    block = site.tensor().block((sym.SymmetryLabel([]),) * 3)
    block[:] = 2
    np.testing.assert_array_equal(site.to_dense().reshape(site.shape()), expected)


@pytest.mark.parametrize("complex_values", [False, True])
def test_supplied_rdms(site_data, complex_values):
    """Each RDM keyword reaches its corresponding inherited getter."""
    rng = np.random.default_rng(42)
    one = [rng.random((2, 2)) for _ in range(3)]
    two = [rng.random(16) for _ in range(4)]
    if complex_values:
        one = [values + 1j * rng.random(values.shape) for values in one]
        two = [values + 1j * rng.random(values.shape) for values in two]
    wavefunction = Wavefunction(
        MPSContainer(
            [make_site(values) for values in site_data],
            ModelOrbitals(2),
            one_rdm_spin_traced=one[0],
            one_rdm_aa=one[1],
            one_rdm_bb=one[2],
            two_rdm_spin_traced=two[0],
            two_rdm_aaaa=two[1],
            two_rdm_aabb=two[2],
            two_rdm_bbbb=two[3],
        )
    )
    assert wavefunction.has_one_rdm_spin_dependent()
    assert wavefunction.has_two_rdm_spin_dependent()
    actual_one = [wavefunction.get_active_one_rdm_spin_traced(), *wavefunction.get_active_one_rdm_spin_dependent()]
    actual_two = [wavefunction.get_active_two_rdm_spin_traced(), *wavefunction.get_active_two_rdm_spin_dependent()]
    for actual, expected in zip(actual_one + actual_two, one + two, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_invalid_constructor_arguments():
    """Native argument failures reach Python as ValueError."""
    label = sym.SymmetryLabel([])
    with pytest.raises(ValueError, match="MPS site tensor must not be null"):
        MPSSite(None, [label], [label], [label])
    with pytest.raises(ValueError, match="MPS requires nonempty sites"):
        MPSContainer([], ModelOrbitals(1))


def chain_annihilators(num_sites):
    """Annihilators on the chain-ordered Fock space of spatial-orbital sites.

    Mode 2*site + spin (alpha 0, beta 1). Bit m of a basis index is the occupation of mode m, and the
    basis state applies creation operators in ascending mode order, so annihilating mode m crosses
    every occupied mode below it.
    """
    dim = 4**num_sites
    operators = []
    for mode in range(2 * num_sites):
        occupied = [state for state in range(dim) if state >> mode & 1]
        signs = [(-1) ** bin(state & ((1 << mode) - 1)).count("1") for state in occupied]
        targets = [state ^ (1 << mode) for state in occupied]
        operators.append(scipy.sparse.csr_matrix((signs, (targets, occupied)), shape=(dim, dim)))
    return operators


def exact_mps_sites(amplitudes):
    """Split a (4,) * n amplitude tensor into sites by successive SVD, without truncation."""
    sites, rest = [], amplitudes.reshape(1, -1)
    for _ in range(amplitudes.ndim - 1):
        left = rest.shape[0]
        u, singular, vh = np.linalg.svd(rest.reshape(left * 4, -1), full_matrices=False)
        keep = singular > 1e-12
        sites.append(make_site(u[:, keep].reshape(left, 4, -1)))
        rest = singular[keep, None] * vh[keep]
    sites.append(make_site(rest.reshape(-1, 4, 1)))
    return sites


def test_coefficients_match_macis_determinants():
    """An exact MPS of the ground state reproduces MACIS's signed determinant coefficients.

    The reference state is diagonalized here in the chain-ordered Fock space with explicit
    Jordan-Wigner operators, so it shares no sign-convention code with get_coefficient or MACIS.
    """
    n, n_alpha, n_beta = 4, 2, 2
    site_order = [2, 0, 3, 1]
    rng = np.random.default_rng(7)
    h1 = rng.normal(size=(n, n))
    h1 = (h1 + h1.T) / 2
    eri = 0.3 * rng.normal(size=(n,) * 4)
    eri = eri + eri.transpose(1, 0, 2, 3)
    eri = eri + eri.transpose(0, 1, 3, 2)
    eri = eri + eri.transpose(2, 3, 0, 1)

    annihilate = chain_annihilators(n)
    chain_site = np.argsort(site_order)

    def excitation(p, q):
        """Spin-summed a_p^dagger a_q, with orbitals placed on their chain sites."""
        return sum(annihilate[2 * chain_site[p] + s].T @ annihilate[2 * chain_site[q] + s] for s in (0, 1))

    excitations = {(p, q): excitation(p, q) for p in range(n) for q in range(n)}
    fock_hamiltonian = sum(h1[p, q] * excitations[p, q] for p, q in excitations)
    for (p, q), e_pq in excitations.items():
        for (r, s), e_rs in excitations.items():
            two_body = e_pq @ e_rs - (excitations[p, s] if q == r else 0)
            fock_hamiltonian = fock_hamiltonian + 0.5 * eri[p, q, r, s] * two_body

    def count(state, spin):
        return sum(state >> (2 * site + spin) & 1 for site in range(n))

    sector = [state for state in range(4**n) if count(state, 0) == n_alpha and count(state, 1) == n_beta]
    energies, vectors = np.linalg.eigh(fock_hamiltonian[sector][:, sector].toarray())
    assert energies[1] - energies[0] > 1e-6
    amplitudes = np.zeros((4,) * n)
    for index, state in enumerate(sector):
        local = tuple((state >> 2 * site & 1) + 2 * (state >> (2 * site + 1) & 1) for site in range(n))
        amplitudes[local] = vectors[index, 0]
    mps = Wavefunction(MPSContainer(exact_mps_sites(amplitudes), ModelOrbitals(n), site_to_orbital_order=site_order))

    hamiltonian = Hamiltonian(
        CanonicalFourCenterHamiltonianContainer(h1, eri.reshape(-1), ModelOrbitals(n), 0.0, np.array([]))
    )
    energy, reference = algorithms.create("multi_configuration_calculator", "macis_cas").run(
        hamiltonian, n_alpha, n_beta
    )
    assert energy == pytest.approx(energies[0], abs=ci_energy_tolerance)
    determinants = reference.get_active_determinants()
    coefficients = np.asarray(reference.get_coefficients())
    assert np.linalg.norm(coefficients) == pytest.approx(1.0, abs=1e-8)

    signed = np.array([mps.get_coefficient(det) for det in determinants])
    phase = np.sign(np.dot(coefficients, signed))
    np.testing.assert_allclose(signed, phase * coefficients, atol=1e-8)

    # Norm and overlap are contracted from the sites. The overlap needs both states on one orbital basis.
    assert mps.norm() == pytest.approx(1.0, abs=1e-8)
    same_basis = Wavefunction(
        MPSContainer(exact_mps_sites(amplitudes), reference.get_orbitals(), site_to_orbital_order=site_order)
    )
    assert same_basis.overlap(reference) == pytest.approx(phase, abs=1e-8)

    # Negative control: the chain-ordered amplitudes without the fermionic sign do not match.
    unsigned = []
    for det in determinants:
        states = det.to_string()
        unsigned.append(amplitudes[tuple(PHYSICAL_STATES.index(states[orbital]) for orbital in site_order)])
    assert not np.allclose(np.abs(np.dot(coefficients, unsigned)), 1.0, atol=1e-6)
