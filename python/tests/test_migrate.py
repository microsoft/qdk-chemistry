"""Tests for the v1 -> v2 migration utilities (``qdk_chemistry.migrate``).

Old-schema fixtures are written by hand to mirror exactly what qdk-chemistry
<= 1.1.0 produced (matrix = list-of-rows in JSON; Eigen column-major matrices in
the ``[rows, cols]`` HDF5 datasets written by ``save_matrix_to_group``).
"""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import json
import pathlib
import warnings

import h5py
import numpy as np
import pytest

from qdk_chemistry import migrate
from qdk_chemistry.data import (
    Ansatz,
    BasisSet,
    Configuration,
    Hamiltonian,
    LatticeGraph,
    Orbitals,
    PauliProductFormulaContainer,
    QpeResult,
    Structure,
    UnitaryRepresentation,
    Wavefunction,
)
from qdk_chemistry.data._spin_channels import spin_channel_matrix, spin_channel_vector
from qdk_chemistry.data.symmetry import axes
from qdk_chemistry.migrate import _orbitals, _sbt, _wavefunction

from .helpers import eightfold_orbit

RNG = np.random.default_rng(20240101)


def _sym(n):
    m = RNG.standard_normal((n, n))
    return (m + m.T) / 2


# --------------------------------------------------------------------------- #
# Old-format JSON builders
# --------------------------------------------------------------------------- #
def _old_orbitals_json(nao, nmo, restricted, coeff, energies=None, active=None, ao_overlap=None):
    doc = {
        "version": "0.1.0",
        "type": "Orbitals",
        "num_atomic_orbitals": nao,
        "num_molecular_orbitals": nmo,
        "is_restricted": restricted,
        "has_overlap_matrix": ao_overlap is not None,
        "coefficients": {"alpha": coeff[0].tolist(), "beta": coeff[1].tolist()},
    }
    if energies is not None:
        doc["energies"] = {"alpha": energies[0].tolist(), "beta": energies[1].tolist()}
    if active is not None:
        doc["active_space_indices"] = {"alpha": active, "beta": active}
    if ao_overlap is not None:
        doc["ao_overlap"] = ao_overlap.tolist()
    return doc


def _old_four_center_json(container_type, restricted, h1, h2, fock, orbitals, cholesky=None):
    doc = {
        "version": "0.1.0",
        "container_type": container_type,
        "core_energy": 1.23,
        "type": "Hermitian",
        "is_restricted": restricted,
        "has_one_body_integrals": True,
        "one_body_integrals_alpha": h1[0].tolist(),
        "has_two_body_integrals": True,
        "two_body_integrals": {"aaaa": h2[0].tolist(), "aabb": h2[1].tolist(), "bbbb": h2[2].tolist()},
        "has_inactive_fock_matrix": True,
        "inactive_fock_matrix_alpha": fock[0].tolist(),
        "orbitals": orbitals,
    }
    if not restricted:
        doc["one_body_integrals_beta"] = h1[1].tolist()
        doc["inactive_fock_matrix_beta"] = fock[1].tolist()
    if cholesky is not None:
        doc["has_ao_cholesky_vectors"] = True
        doc["ao_cholesky_vectors"] = cholesky.tolist()
    return doc


def _old_qpe_result_json():
    return {
        "version": "0.1.0",
        "method": "iterative",
        "evolution_time": 0.25,
        "phase_fraction": 0.125,
        "phase_angle": float(np.pi / 4),
        "canonical_phase_fraction": 0.125,
        "canonical_phase_angle": float(np.pi / 4),
        "raw_energy": 3.0,
        "branching": [-1.0, 3.0, 7.0],
        "resolved_energy": 3.0,
        "bits_msb_first": [0, 0, 1],
        "bitstring_msb_first": "001",
        "metadata": {"source": "v1"},
    }


# --------------------------------------------------------------------------- #
# Old-format HDF5 builders (replicate the v1.1.0 C++ layout)
# --------------------------------------------------------------------------- #
def _write_matrix(group, name, matrix):
    # save_matrix_to_group writes Eigen column-major data into a [rows, cols]
    # dataset, i.e. the row-major bytes equal the column-major flattening.
    matrix = np.asarray(matrix, dtype=np.float64)
    group.create_dataset(name, data=matrix.flatten("F").reshape(matrix.shape))


def _write_vector(group, name, vector):
    group.create_dataset(name, data=np.asarray(vector, dtype=np.float64).ravel())


def _write_old_orbitals_h5(group, nao, nmo, restricted, coeff, energies=None, active=None, ao_overlap=None):
    group.attrs["version"] = "0.1.0"
    metadata = group.create_group("metadata")
    metadata.attrs["type"] = "Orbitals"
    metadata.create_dataset("num_atomic_orbitals", data=np.uint32(nao))
    metadata.create_dataset("num_molecular_orbitals", data=np.uint32(nmo))
    metadata.create_dataset("is_restricted", data=bool(restricted))
    _write_matrix(group, "coefficients_alpha", coeff[0])
    _write_matrix(group, "coefficients_beta", coeff[1])
    if energies is not None:
        _write_vector(group, "energies_alpha", energies[0])
        _write_vector(group, "energies_beta", energies[1])
    if active is not None:
        _write_vector(group, "active_space_indices_alpha", np.array(active))
        _write_vector(group, "active_space_indices_beta", np.array(active))
    if ao_overlap is not None:
        _write_matrix(group, "ao_overlap", ao_overlap)


def _write_old_four_center_h5(group, container_type, restricted, h1, h2, fock, orb_writer, cholesky=None):
    group.attrs["version"] = "0.1.0"
    group.attrs["container_type"] = container_type
    metadata = group.create_group("metadata")
    metadata.attrs["core_energy"] = 1.23
    metadata.attrs["type"] = "Hermitian"
    metadata.attrs["is_restricted"] = bool(restricted)
    _write_matrix(group, "one_body_integrals_alpha", h1[0])
    _write_vector(group, "two_body_integrals_aaaa", h2[0])
    _write_matrix(group, "inactive_fock_matrix_alpha", fock[0])
    if not restricted:
        _write_matrix(group, "one_body_integrals_beta", h1[1])
        _write_vector(group, "two_body_integrals_aabb", h2[1])
        _write_vector(group, "two_body_integrals_bbbb", h2[2])
        _write_matrix(group, "inactive_fock_matrix_beta", fock[1])
    if cholesky is not None:
        _write_matrix(group, "ao_cholesky_vectors", cholesky)
    orb_writer(group.create_group("orbitals"))


# --------------------------------------------------------------------------- #
# QPE result
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("source_format", "output_format"),
    [("json", "json"), ("json", "hdf5"), ("hdf5", "json"), ("hdf5", "hdf5")],
)
def test_qpe_result(tmp_path, source_format, output_format):
    source_suffix = "json" if source_format == "json" else "h5"
    output_suffix = "json" if output_format == "json" else "h5"
    src = tmp_path / f"qpe_old.qpe_result.{source_suffix}"
    dst = tmp_path / f"qpe_new.qpe_result.{output_suffix}"
    old = _old_qpe_result_json()

    if source_format == "json":
        src.write_text(json.dumps(old))
    else:
        with h5py.File(src, "w") as handle:
            handle.attrs.update(
                {key: old[key] for key in old if key not in {"branching", "bits_msb_first", "metadata"}}
            )
            handle.attrs["metadata"] = json.dumps(old["metadata"])
            handle.create_dataset("branching", data=old["branching"])
            handle.create_dataset("bits_msb_first", data=old["bits_msb_first"])

    migrate.convert_file(src, dst)
    result = QpeResult.from_file(str(dst), output_format)

    expected = {key: value for key, value in old.items() if key != "evolution_time"}
    expected["version"] = "0.2.0"
    assert result.to_json() == expected

    with pytest.raises(migrate.MigrationError, match="No migration step"):
        migrate.convert_file(dst, tmp_path / f"qpe_again.qpe_result.{output_suffix}")


# --------------------------------------------------------------------------- #
# Lattice graph
# --------------------------------------------------------------------------- #
def _write_old_lattice_graph(path, source_format):
    """Write a weighted three-site path in the unversioned LatticeGraph layout."""
    adjacency = [[0, 1, 1.5], [1, 0, 1.5], [1, 2, -0.5], [2, 1, -0.5]]
    coloring = [[0, 1, 0], [1, 2, 1]]
    if source_format == "json":
        doc = {"num_sites": 3, "is_symmetric": True, "adjacency_sparse": adjacency, "edge_coloring": coloring}
        path.write_text(json.dumps(doc))
    else:
        with h5py.File(path, "w") as handle:
            handle.attrs["num_sites"] = np.uint64(3)
            handle.attrs["is_symmetric"] = True
            handle.create_dataset("adjacency_sparse", data=np.array(adjacency, dtype=np.float64))
            handle.create_dataset("edge_coloring", data=np.array(coloring, dtype=np.float64))


@pytest.mark.parametrize(
    ("source_format", "output_format"),
    [("json", "json"), ("json", "hdf5"), ("hdf5", "json"), ("hdf5", "hdf5")],
)
def test_lattice_graph(tmp_path, source_format, output_format):
    src = tmp_path / f"old.lattice_graph.{'json' if source_format == 'json' else 'h5'}"
    dst = tmp_path / f"new.lattice_graph.{'json' if output_format == 'json' else 'h5'}"
    _write_old_lattice_graph(src, source_format)
    with pytest.raises(RuntimeError, match=r"qdk_chemistry\.migrate"):
        LatticeGraph.from_file(src, source_format)

    migrate.convert_file(src, dst)
    graph = LatticeGraph.from_file(dst, output_format)
    np.testing.assert_array_equal(graph.adjacency_matrix(), [[0.0, 1.5, 0.0], [1.5, 0.0, -0.5], [0.0, -0.5, 0.0]])
    assert graph.edge_coloring == {(0, 1): 0, (1, 2): 1}
    assert graph.edge_labels == {}

    with pytest.raises(migrate.MigrationError, match="No migration step"):
        migrate.convert_file(dst, tmp_path / f"again.lattice_graph.{'json' if output_format == 'json' else 'h5'}")


# --------------------------------------------------------------------------- #
# Pauli product formula
# --------------------------------------------------------------------------- #
def _write_old_product_formula(path, source_format, step_reps=3):
    """Write twelve terms in the 0.2.0 layout, so HDF5 term indices reach two digits."""
    step_terms = [{"pauli_term": {str(i % 3): "XYZ"[i % 3]}, "angle": 0.1 * (i + 1)} for i in range(12)]
    header = {"version": "0.2.0", "container_type": "pauli_product_formula", "step_reps": step_reps, "num_qubits": 3}
    if source_format == "json":
        path.write_text(json.dumps({**header, "step_terms": step_terms, "scale": 1.7}))
    else:
        with h5py.File(path, "w") as handle:
            handle.attrs.update({**header, "scale": 1.7})
            terms = handle.create_group("step_terms")
            for i, term in enumerate(step_terms):
                term_group = terms.create_group(f"term_{i}")
                term_group.attrs["angle"] = term["angle"]
                term_group.create_group("pauli_term").attrs.update(term["pauli_term"])
    return step_terms


@pytest.mark.parametrize("type_token", ["unitary_representation", "pauli_product_formula_container"])
@pytest.mark.parametrize("step_reps", [1, 3])
@pytest.mark.parametrize(
    ("source_format", "output_format"),
    [("json", "json"), ("json", "hdf5"), ("hdf5", "json"), ("hdf5", "hdf5")],
)
def test_pauli_product_formula(tmp_path, type_token, source_format, output_format, step_reps):
    src = tmp_path / f"old.{type_token}.{'json' if source_format == 'json' else 'h5'}"
    dst = tmp_path / f"new.{type_token}.{'json' if output_format == 'json' else 'h5'}"
    step_terms = _write_old_product_formula(src, source_format, step_reps)
    data_class = UnitaryRepresentation if type_token == "unitary_representation" else PauliProductFormulaContainer
    with pytest.raises(RuntimeError, match=r"qdk_chemistry\.migrate"):
        data_class.from_file(src, source_format)

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        migrate.convert_file(src, dst)
    assert len(emitted) == int(step_reps > 1)
    if emitted:
        assert emitted[0].category is UserWarning
        assert "scale is preserved unchanged" in str(emitted[0].message)
        assert "Rebuild" in str(emitted[0].message)

    restored = data_class.from_file(dst, output_format)
    formula = restored.get_container() if type_token == "unitary_representation" else restored
    assert formula.to_json() == {
        "version": "0.3.0",
        "container_type": "pauli_product_formula",
        "step_terms": step_terms,
        "step_reps": step_reps,
        "num_qubits": 3,
        "scale": 1.7,
        "prefix_terms": [],
        "suffix_terms": [],
    }

    with pytest.raises(migrate.MigrationError, match="No migration step"):
        migrate.convert_file(dst, tmp_path / f"again.{type_token}.{'json' if output_format == 'json' else 'h5'}")


def test_other_unitary_containers_need_no_migration(tmp_path):
    src = tmp_path / "old.unitary_representation.json"
    src.write_text(json.dumps({"version": "0.2.0", "container_type": "lcu"}))
    with pytest.raises(migrate.MigrationError, match="load without conversion"):
        migrate.convert_file(src, tmp_path / "new.unitary_representation.json")


@pytest.mark.parametrize(
    ("source_format", "output_format"),
    [("json", "json"), ("json", "hdf5"), ("hdf5", "json"), ("hdf5", "hdf5")],
)
def test_hubbard_plaquette(tmp_path, source_format, output_format):
    """A plaquette evolution written before its Trotter order was stored migrates as second order."""
    old = {
        "version": "0.1.0",
        "container_type": "hubbard_plaquette",
        "width": 4,
        "height": 4,
        "interaction_angle": 0.1,
        "constant_shift": 0.3,
        "hopping_angle": 0.2,
        "step_reps": 3,
        "scale": 1.5,
    }
    src = tmp_path / f"old.unitary_representation.{'json' if source_format == 'json' else 'h5'}"
    dst = tmp_path / f"new.unitary_representation.{'json' if output_format == 'json' else 'h5'}"
    if source_format == "json":
        src.write_text(json.dumps(old))
    else:
        with h5py.File(src, "w") as handle:
            handle.attrs.update({"version": "0.1.0", "container_type": "hubbard_plaquette", "payload": json.dumps(old)})
    with pytest.raises(RuntimeError, match=r"qdk_chemistry\.migrate"):
        UnitaryRepresentation.from_file(src, source_format)

    migrate.convert_file(src, dst)
    restored = UnitaryRepresentation.from_file(dst, output_format).get_container()
    assert restored.to_json() == {**old, "version": "0.2.0", "order": 2}

    with pytest.raises(migrate.MigrationError, match="No migration step"):
        migrate.convert_file(
            dst, tmp_path / f"again.unitary_representation.{'json' if output_format == 'json' else 'h5'}"
        )


# --------------------------------------------------------------------------- #
# Orbitals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_orbitals_restricted(tmp_path, fmt):
    nao, nmo = 4, 3
    coeff = RNG.standard_normal((nao, nmo))
    energies = RNG.standard_normal(nmo)
    overlap = _sym(nao)
    src = tmp_path / f"a.orbitals.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"a_new.orbitals.{'json' if fmt == 'json' else 'h5'}"
    if fmt == "json":
        src.write_text(
            json.dumps(_old_orbitals_json(nao, nmo, True, (coeff, coeff), (energies, energies), [0, 1, 2], overlap))
        )
    else:
        with h5py.File(src, "w") as handle:
            _write_old_orbitals_h5(handle, nao, nmo, True, (coeff, coeff), (energies, energies), [0, 1, 2], overlap)

    migrate.convert_file(src, dst)
    orb = Orbitals.from_file(str(dst), fmt)
    alpha_coeff = spin_channel_matrix(orb.coefficients(), axes.alpha())
    alpha_energies = spin_channel_vector(orb.energies(), axes.alpha())
    assert np.allclose(alpha_coeff, coeff)
    assert np.allclose(alpha_energies, energies)
    assert orb.is_restricted()
    assert orb.get_num_atomic_orbitals() == nao


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_orbitals_unrestricted(tmp_path, fmt):
    nao, nmo = 4, 3
    ca, cb = RNG.standard_normal((nao, nmo)), RNG.standard_normal((nao, nmo))
    src = tmp_path / f"b.orbitals.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"b_new.orbitals.{'json' if fmt == 'json' else 'h5'}"
    if fmt == "json":
        src.write_text(json.dumps(_old_orbitals_json(nao, nmo, False, (ca, cb))))
    else:
        with h5py.File(src, "w") as handle:
            _write_old_orbitals_h5(handle, nao, nmo, False, (ca, cb))
    migrate.convert_file(src, dst)
    orb = Orbitals.from_file(str(dst), fmt)
    coefficients = orb.coefficients()
    x = spin_channel_matrix(coefficients, axes.alpha())
    y = spin_channel_matrix(coefficients, axes.beta())
    assert not orb.is_restricted()
    assert np.allclose(x, ca)
    assert np.allclose(y, cb)


# --------------------------------------------------------------------------- #
# Hamiltonian: four-center and cholesky -> four-center
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "hdf5"])
@pytest.mark.parametrize("container_type", ["canonical_four_center", "cholesky"])
def test_hamiltonian_restricted(tmp_path, fmt, container_type):
    norb = 3
    ocoeff = RNG.standard_normal((norb, norb))
    h1, fock = _sym(norb), _sym(norb)
    h2 = RNG.standard_normal(norb**4)
    cholesky = RNG.standard_normal((norb * norb, 5)) if container_type == "cholesky" else None
    src = tmp_path / f"c.hamiltonian.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"c_new.hamiltonian.{'json' if fmt == 'json' else 'h5'}"

    if fmt == "json":
        orb = _old_orbitals_json(norb, norb, True, (ocoeff, ocoeff))
        container = _old_four_center_json(container_type, True, (h1, h1), (h2, h2, h2), (fock, fock), orb, cholesky)
        src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    else:
        with h5py.File(src, "w") as handle:
            handle.attrs["version"] = "0.1.0"
            group = handle.create_group("container")
            _write_old_four_center_h5(
                group,
                container_type,
                True,
                (h1, h1),
                (h2, h2, h2),
                (fock, fock),
                lambda g: _write_old_orbitals_h5(g, norb, norb, True, (ocoeff, ocoeff)),
                cholesky,
            )

    migrate.convert_file(src, dst)
    ham = Hamiltonian.from_file(str(dst), fmt)
    # The v1 cholesky container is migrated to a four-center container.
    assert ham.get_container_type() == "canonical_four_center"
    alpha_h1, _ = ham.get_one_body_integrals()
    aaaa, aabb, bbbb = ham.get_two_body_integrals()
    assert np.allclose(alpha_h1, h1)
    assert np.allclose(aaaa, h2)
    assert np.allclose(aabb, h2)
    assert np.allclose(bbbb, h2)
    assert abs(ham.get_core_energy() - 1.23) < 1e-12


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_hamiltonian_unrestricted(tmp_path, fmt):
    norb = 3
    ca, cb = RNG.standard_normal((norb, norb)), RNG.standard_normal((norb, norb))
    h1a, h1b = _sym(norb), _sym(norb)
    fa, fb = _sym(norb), _sym(norb)
    aaaa, aabb, bbbb = (RNG.standard_normal(norb**4) for _ in range(3))
    src = tmp_path / f"d.hamiltonian.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"d_new.hamiltonian.{'json' if fmt == 'json' else 'h5'}"

    if fmt == "json":
        orb = _old_orbitals_json(norb, norb, False, (ca, cb))
        container = _old_four_center_json("canonical_four_center", False, (h1a, h1b), (aaaa, aabb, bbbb), (fa, fb), orb)
        src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    else:
        with h5py.File(src, "w") as handle:
            handle.attrs["version"] = "0.1.0"
            group = handle.create_group("container")
            _write_old_four_center_h5(
                group,
                "canonical_four_center",
                False,
                (h1a, h1b),
                (aaaa, aabb, bbbb),
                (fa, fb),
                lambda g: _write_old_orbitals_h5(g, norb, norb, False, (ca, cb)),
            )

    migrate.convert_file(src, dst)
    ham = Hamiltonian.from_file(str(dst), fmt)
    oa, ob = ham.get_one_body_integrals()
    g_aaaa, g_aabb, g_bbbb = ham.get_two_body_integrals()
    assert np.allclose(oa, h1a)
    assert np.allclose(ob, h1b)
    assert np.allclose(g_aaaa, aaaa)
    assert np.allclose(g_aabb, aabb)
    assert np.allclose(g_bbbb, bbbb)


# --------------------------------------------------------------------------- #
# Genuine (three-center) Cholesky -> preserved as a Cholesky container
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "hdf5"])
@pytest.mark.parametrize("restricted", [True, False])
def test_cholesky_three_center_preserved(tmp_path, fmt, restricted):
    # The later v1 Cholesky container stored MO three-center vectors L[pq, aux]
    # (not a dense four-center). They are the current Cholesky data model, so the
    # container is preserved and (pq|rs) reconstructs as sum_aux L[pq,aux] L[rs,aux].
    norb, naux = 2, 3
    ca, cb = RNG.standard_normal((norb, norb)), RNG.standard_normal((norb, norb))
    h1a, h1b = _sym(norb), _sym(norb)
    fa, fb = _sym(norb), _sym(norb)
    la, lb = RNG.standard_normal((norb * norb, naux)), RNG.standard_normal((norb * norb, naux))
    if restricted:
        cb, h1b, fb, lb = ca, h1a, fa, la
    src = tmp_path / f"chol.hamiltonian.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"chol_new.hamiltonian.{'json' if fmt == 'json' else 'h5'}"

    if fmt == "json":
        orb = _old_orbitals_json(norb, norb, restricted, (ca, cb), active=[0, 1])
        three_center = {"aa": la.tolist()} if restricted else {"aa": la.tolist(), "bb": lb.tolist()}
        container = {
            "version": "0.1.0",
            "container_type": "cholesky",
            "core_energy": 1.23,
            "type": "Hermitian",
            "is_restricted": restricted,
            "one_body_integrals_alpha": h1a.tolist(),
            "three_center_integrals": three_center,
            "inactive_fock_matrix_alpha": fa.tolist(),
            "orbitals": orb,
        }
        if not restricted:
            container["one_body_integrals_beta"] = h1b.tolist()
            container["inactive_fock_matrix_beta"] = fb.tolist()
        src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    else:
        with h5py.File(src, "w") as handle:
            handle.attrs["version"] = "0.1.0"
            group = handle.create_group("container")
            group.attrs["version"] = "0.1.0"
            group.attrs["container_type"] = "cholesky"
            metadata = group.create_group("metadata")
            metadata.attrs["core_energy"] = 1.23
            metadata.attrs["type"] = "Hermitian"
            metadata.attrs["is_restricted"] = restricted
            _write_matrix(group, "one_body_integrals_alpha", h1a)
            _write_matrix(group, "three_center_integrals_aa", la)
            _write_matrix(group, "inactive_fock_matrix_alpha", fa)
            if not restricted:
                _write_matrix(group, "one_body_integrals_beta", h1b)
                _write_matrix(group, "three_center_integrals_bb", lb)
                _write_matrix(group, "inactive_fock_matrix_beta", fb)
            _write_old_orbitals_h5(group.create_group("orbitals"), norb, norb, restricted, (ca, cb), active=[0, 1])

    migrate.convert_file(src, dst)
    ham = Hamiltonian.from_file(str(dst), fmt)
    assert ham.get_container_type() == "cholesky"
    assert abs(ham.get_core_energy() - 1.23) < 1e-12
    assert np.allclose(ham.get_one_body_integrals()[0], h1a)
    aaaa, aabb, bbbb = ham.get_two_body_integrals()
    assert np.allclose(np.asarray(aaaa).ravel(), (la @ la.T).ravel())
    assert np.allclose(np.asarray(aabb).ravel(), (la @ lb.T).ravel())
    assert np.allclose(np.asarray(bbbb).ravel(), (lb @ lb.T).ravel())


# --------------------------------------------------------------------------- #
# Sparse Hamiltonian
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_sparse(tmp_path, fmt):
    norb = 3
    one_body = [[0, 1, 1.0], [1, 0, 1.0], [1, 2, 0.5], [2, 1, 0.5]]
    two_body = [[0, 0, 1, 1, 0.7], [0, 1, 1, 0, 0.3]]
    src = tmp_path / f"e.hamiltonian.{'json' if fmt == 'json' else 'h5'}"
    dst = tmp_path / f"e_new.hamiltonian.{'json' if fmt == 'json' else 'h5'}"

    if fmt == "json":
        container = {
            "version": "0.1.0",
            "container_type": "sparse",
            "core_energy": 2.5,
            "type": "Hermitian",
            "is_restricted": True,
            "num_orbitals": norb,
            "has_one_body_integrals": True,
            "one_body_integrals_alpha_sparse": one_body,
            "has_two_body_integrals": True,
            "two_body_integrals_sparse": two_body,
        }
        src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    else:
        # The v1 HDF5 sparse format packs index pairs into the bytes of a double
        # (uint32[2] -> double), so one-body rows are [pack(row, col), value] and
        # two-body rows are [pack(p, q), pack(r, s), value].
        def pack(a, b):
            return np.array([a, b], dtype=np.uint32).view(np.float64)[0]

        ob_packed = np.array([[pack(r, c), v] for r, c, v in one_body], dtype=np.float64)
        tb_packed = np.array([[pack(p, q), pack(r, s), v] for p, q, r, s, v in two_body], dtype=np.float64)
        with h5py.File(src, "w") as handle:
            handle.attrs["version"] = "0.1.0"
            group = handle.create_group("container")
            group.attrs["version"] = "0.1.0"
            group.attrs["container_type"] = "sparse"
            metadata = group.create_group("metadata")
            metadata.attrs["core_energy"] = 2.5
            metadata.attrs["type"] = "Hermitian"
            metadata.attrs["is_restricted"] = True
            ob = group.create_dataset("one_body_integrals_alpha_sparse", data=ob_packed)
            ob.attrs["num_orbitals"] = np.int32(norb)
            group.create_dataset("two_body_integrals_sparse", data=tb_packed)

    migrate.convert_file(src, dst)
    ham = Hamiltonian.from_file(str(dst), fmt)
    assert ham.get_container_type() == "sparse"
    assert abs(ham.get_core_energy() - 2.5) < 1e-12
    aaaa, _, _ = ham.get_two_body_integrals()
    flat = np.asarray(aaaa).reshape(norb, norb, norb, norb)
    assert abs(flat[0, 0, 1, 1] - 0.7) < 1e-12
    assert abs(flat[0, 1, 1, 0] - 0.3) < 1e-12
    # Legacy entries stand for their whole 8-fold class.
    assert abs(flat[1, 1, 0, 0] - 0.7) < 1e-12
    assert abs(flat[1, 0, 1, 0] - 0.3) < 1e-12


def _write_v1_sparse_hdf5(
    path, norb, one_body, two_body, *, norb_on_one_body=True, norb_in_metadata=False, version="0.1.0"
):
    """Write a v1 sparse-container HDF5 file, whose layout 0.2.0 kept, controlling where num_orbitals lives."""

    def pack(a, b):
        return np.array([a, b], dtype=np.uint32).view(np.float64)[0]

    ob_packed = np.array([[pack(r, c), v] for r, c, v in one_body], dtype=np.float64)
    tb_packed = np.array([[pack(p, q), pack(r, s), v] for p, q, r, s, v in two_body], dtype=np.float64)
    with h5py.File(path, "w") as handle:
        handle.attrs["version"] = "0.1.0"
        group = handle.create_group("container")
        group.attrs["version"] = version
        group.attrs["container_type"] = "sparse"
        metadata = group.create_group("metadata")
        metadata.attrs["core_energy"] = 2.5
        metadata.attrs["type"] = "Hermitian"
        metadata.attrs["is_restricted"] = True
        if norb_in_metadata:
            metadata.create_dataset("num_orbitals", data=np.int32(norb))
        one_body_ds = group.create_dataset("one_body_integrals_alpha_sparse", data=ob_packed)
        if norb_on_one_body:
            one_body_ds.attrs["num_orbitals"] = np.int32(norb)
        group.create_dataset("two_body_integrals_sparse", data=tb_packed)


def test_sparse_num_orbitals_from_metadata_dataset(tmp_path):
    # Regression: num_orbitals stored as a scalar dataset in metadata (not an
    # attribute) must be read as its value, not silently defaulted to 0.
    norb = 3
    src = tmp_path / "e.hamiltonian.h5"
    dst = tmp_path / "e_new.hamiltonian.h5"
    _write_v1_sparse_hdf5(
        src,
        norb,
        [[0, 1, 1.0], [1, 0, 1.0]],
        [[0, 0, 1, 1, 0.7], [0, 1, 1, 0, 0.3]],
        norb_on_one_body=False,
        norb_in_metadata=True,
    )
    migrate.convert_file(src, dst)
    ham = Hamiltonian.from_file(str(dst), "hdf5")
    aaaa, _, _ = ham.get_two_body_integrals()
    flat = np.asarray(aaaa).reshape(norb, norb, norb, norb)
    assert abs(flat[0, 0, 1, 1] - 0.7) < 1e-12


def test_sparse_missing_num_orbitals_raises(tmp_path):
    # Regression: a sparse container with no num_orbitals anywhere must fail
    # loudly rather than build a zero-orbital Hamiltonian.
    src = tmp_path / "e.hamiltonian.h5"
    _write_v1_sparse_hdf5(src, 3, [[0, 1, 1.0]], [[0, 0, 1, 1, 0.7]], norb_on_one_body=False, norb_in_metadata=False)
    with pytest.raises(migrate.MigrationError, match="num_orbitals"):
        migrate.convert_file(src, tmp_path / "e_new.hamiltonian.h5")


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_sparse_0_2_0_stores_every_eightfold_class_member(tmp_path, fmt):
    """Version 0.2.0 read each entry, including partial classes, as its whole 8-fold class."""
    norb = 3
    two_body = [[0, 1, 0, 2, 0.5], [0, 0, 1, 1, 0.7], [2, 2, 2, 2, 0.3], [1, 2, 1, 2, -0.1], [2, 1, 1, 2, -0.1]]
    suffix = "json" if fmt == "json" else "h5"
    src = tmp_path / f"e.hamiltonian.{suffix}"
    if fmt == "json":
        container = {
            "version": "0.2.0",
            "container_type": "sparse",
            "core_energy": 2.5,
            "type": "Hermitian",
            "is_restricted": True,
            "num_orbitals": norb,
            "has_one_body_integrals": True,
            "one_body_integrals_alpha_sparse": [[0, 0, 1.0]],
            "two_body_integrals": _sbt.sparse_rank4_dict(two_body, norb),
        }
        src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    else:
        _write_v1_sparse_hdf5(src, norb, [[0, 0, 1.0]], two_body, version="0.2.0")

    dst = tmp_path / f"e_new.hamiltonian.{suffix}"
    migrate.convert_file(src, dst)
    expected = np.zeros((norb,) * 4)
    for *indices, value in two_body:
        for member in eightfold_orbit(tuple(indices)):
            expected[member] = value
    actual = np.asarray(Hamiltonian.from_file(str(dst), fmt).get_two_body_integrals()[0])
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected)


@pytest.mark.parametrize("partner", [-0.2, 0.7 * (1 + 1e-8), float("nan")])
def test_sparse_inconsistent_eightfold_class_refused(tmp_path, partner):
    """A class whose stored members differ beyond round-off has no unambiguous 0.2.0 meaning."""
    src = tmp_path / "e.hamiltonian.h5"
    two_body = [[0, 1, 0, 1, 0.7], [1, 0, 1, 0, 0.7], [0, 1, 1, 0, partner]]
    _write_v1_sparse_hdf5(src, 2, [[0, 0, 1.0]], two_body, version="0.2.0")
    with pytest.raises(migrate.MigrationError, match="cannot be migrated unambiguously"):
        migrate.convert_file(src, tmp_path / "e_new.hamiltonian.h5")


def test_sparse_eightfold_class_round_off_migrated(tmp_path):
    """Round-off between class members migrates to the value 0.2.0 mapped."""
    src = tmp_path / "e.hamiltonian.h5"
    dst = tmp_path / "e_new.hamiltonian.h5"
    two_body = [[0, 1, 0, 1, 0.7], [0, 1, 1, 0, np.nextafter(0.7, 1.0)]]
    _write_v1_sparse_hdf5(src, 2, [[0, 0, 1.0]], two_body, version="0.2.0")
    migrate.convert_file(src, dst)
    actual = np.asarray(Hamiltonian.from_file(str(dst), "hdf5").get_two_body_integrals()[0]).reshape((2,) * 4)
    assert actual[0, 1, 1, 0] == 0.7


def test_sparse_0_2_0_non_hermitian_entries_stay_literal(tmp_path):
    """The 8-fold reading applied only to Hermitian integrals, so non-Hermitian entries migrate as stored."""
    norb = 3
    two_body = [[0, 1, 0, 1, 0.7], [1, 0, 1, 0, 0.6], [0, 1, 0, 2, 0.5]]
    container = {
        "version": "0.2.0",
        "container_type": "sparse",
        "core_energy": 2.5,
        "type": "NonHermitian",
        "is_restricted": True,
        "num_orbitals": norb,
        "has_one_body_integrals": True,
        "one_body_integrals_alpha_sparse": [[0, 0, 1.0]],
        "two_body_integrals": _sbt.sparse_rank4_dict(two_body, norb),
    }
    src = tmp_path / "e.hamiltonian.json"
    src.write_text(json.dumps({"version": "0.1.0", "container": container}))
    dst = tmp_path / "e_new.hamiltonian.json"
    migrate.convert_file(src, dst)
    expected = np.zeros((norb,) * 4)
    for *indices, value in two_body:
        expected[tuple(indices)] = value
    actual = np.asarray(Hamiltonian.from_file(str(dst), "json").get_two_body_integrals()[0])
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected)


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_current_sparse_reports_its_serialization_version(tmp_path, fmt):
    """An already-current sparse file is refused with its own version, not the internal step key."""
    suffix = "json" if fmt == "json" else "h5"
    src = tmp_path / f"e.hamiltonian.{suffix}"
    _write_v1_sparse_hdf5(tmp_path / "old.hamiltonian.h5", 2, [[0, 0, 1.0]], [[0, 0, 0, 0, 0.5]], version="0.2.0")
    migrate.convert_file(tmp_path / "old.hamiltonian.h5", src)
    with pytest.raises(migrate.MigrationError, match=r"version '0\.3\.0'") as error:
        migrate.convert_file(src, tmp_path / f"e_new.hamiltonian.{suffix}")
    assert "sparse 0.3.0" not in str(error.value)


# --------------------------------------------------------------------------- #
# Wavefunction containers: state_vector and amplitude variants
# --------------------------------------------------------------------------- #
def _config(occ):
    return json.loads(Configuration.from_spin_half_string(occ).to_json())


def test_wavefunction_sd(tmp_path):
    norb = 2
    coeff = np.array([[1.0, 0.2], [0.0, 0.9]])
    orb = _old_orbitals_json(norb, norb, True, (coeff, coeff), active=[0, 1])
    src = tmp_path / "a.wavefunction.json"
    dst = tmp_path / "a_new.wavefunction.json"
    doc = {
        "version": "0.1.0",
        "container_type": "sd",
        "container": {
            "version": "0.1.0",
            "container_type": "sd",
            "wavefunction_type": "self_dual",
            "orbitals": orb,
            "determinant": _config("ud"),
        },
    }
    src.write_text(json.dumps(doc))
    migrate.convert_file(src, dst)
    wf = Wavefunction.from_json_file(str(dst))
    assert wf.get_container_type() == "state_vector"


def test_wavefunction_cas_with_rdms(tmp_path):
    norb = 2
    coeff = np.array([[1.0, 0.2], [0.0, 0.9]])
    orb = _old_orbitals_json(norb, norb, True, (coeff, coeff), active=[0, 1])
    one_aa = np.array([[1.0, 0.1], [0.1, 0.5]])
    one_bb = np.array([[0.9, 0.0], [0.0, 0.4]])
    t_aaaa = np.arange(16, dtype=float)
    t_aabb = np.arange(16, dtype=float) + 100
    t_bbbb = np.arange(16, dtype=float) + 200
    container = {
        "version": "0.1.0",
        "container_type": "cas",
        "wavefunction_type": "self_dual",
        "is_complex": False,
        "coefficients": [0.9, 0.1],
        "configuration_set": {"orbitals": orb, "configurations": [_config("ud"), _config("du")]},
        "rdms": {
            "is_one_rdm_aa_complex": False,
            "one_rdm_aa": one_aa.tolist(),
            "is_one_rdm_bb_complex": False,
            "one_rdm_bb": one_bb.tolist(),
            "is_two_rdm_aaaa_complex": False,
            "two_rdm_aaaa": t_aaaa.tolist(),
            "is_two_rdm_aabb_complex": False,
            "two_rdm_aabb": t_aabb.tolist(),
            "is_two_rdm_bbbb_complex": False,
            "two_rdm_bbbb": t_bbbb.tolist(),
        },
    }
    src = tmp_path / "b.wavefunction.json"
    dst = tmp_path / "b_new.wavefunction.json"
    src.write_text(json.dumps({"version": "0.1.0", "container_type": "cas", "container": container}))
    migrate.convert_file(src, dst)
    wf = Wavefunction.from_json_file(str(dst))
    assert wf.get_container_type() == "state_vector"
    aaaa, aabb, bbbb = wf.get_active_two_rdm_spin_dependent()
    assert np.allclose(np.asarray(aaaa).ravel(), t_aaaa)
    assert np.allclose(np.asarray(aabb).ravel(), t_aabb)
    assert np.allclose(np.asarray(bbbb).ravel(), t_bbbb)
    oaa, obb = wf.get_active_one_rdm_spin_dependent()
    assert np.allclose(np.asarray(oaa), one_aa)
    assert np.allclose(np.asarray(obb), one_bb)


def _nested_sd(orb, occ):
    return {
        "version": "0.1.0",
        "container_type": "sd",
        "container": {
            "version": "0.1.0",
            "container_type": "sd",
            "wavefunction_type": "self_dual",
            "orbitals": orb,
            "determinant": _config(occ),
        },
    }


def test_wavefunction_mp2(tmp_path):
    norb = 2
    coeff = np.eye(norb)
    orb = _old_orbitals_json(norb, norb, True, (coeff, coeff), active=[0, 1])
    container = {"version": "0.1.0", "type": "mp2", "orbitals": orb, "wavefunction": _nested_sd(orb, "ud")}
    src = tmp_path / "c.wavefunction.json"
    dst = tmp_path / "c_new.wavefunction.json"
    src.write_text(json.dumps({"version": "0.1.0", "container_type": "mp2", "container": container}))
    migrate.convert_file(src, dst)
    wf = Wavefunction.from_json_file(str(dst))
    assert wf.get_container_type() == "amplitude"


def test_wavefunction_cc(tmp_path):
    norb = 4
    coeff = np.eye(norb)
    orb = _old_orbitals_json(norb, norb, True, (coeff, coeff), active=[0, 1, 2, 3])
    t1 = (np.arange(3, dtype=float) * 0.1).tolist()
    t2 = (np.arange(9, dtype=float) * 0.01).tolist()
    container = {
        "version": "0.1.0",
        "container_type": "coupled_cluster",
        "is_complex": False,
        "orbitals": orb,
        "wavefunction": _nested_sd(orb, "ud00"),
        "t1_amplitudes_aa": t1,
        "t1_amplitudes_bb": t1,
        "t2_amplitudes_abab": t2,
        "t2_amplitudes_aaaa": t2,
        "t2_amplitudes_bbbb": t2,
    }
    src = tmp_path / "d.wavefunction.json"
    dst = tmp_path / "d_new.wavefunction.json"
    src.write_text(json.dumps({"version": "0.1.0", "container_type": "coupled_cluster", "container": container}))
    migrate.convert_file(src, dst)
    wf = Wavefunction.from_json_file(str(dst))
    assert wf.get_container_type() == "amplitude"


# --------------------------------------------------------------------------- #
# Deserializers reject old files and point at the converter
# --------------------------------------------------------------------------- #
def test_old_file_rejected_with_guidance(tmp_path):
    old = tmp_path / "x.orbitals.json"
    old.write_text(json.dumps(_old_orbitals_json(1, 1, True, (np.ones((1, 1)), np.ones((1, 1))))))
    with pytest.raises(RuntimeError, match=r"qdk_chemistry\.migrate") as excinfo:
        Orbitals.from_json_file(str(old))
    assert "qdk_chemistry.migrate" in str(excinfo.value)


def test_unknown_type_raises(tmp_path):
    bad = tmp_path / "x.unknown.json"
    bad.write_text("{}")
    with pytest.raises(migrate.MigrationError):
        migrate.convert_file(bad, tmp_path / "y.unknown.json")


def test_convert_file_rejects_in_place(tmp_path):
    # Migrating a file onto itself would truncate the source before producing
    # valid output, so it must be rejected up front and leave the original intact.
    src = tmp_path / "x.orbitals.json"
    original = json.dumps(_old_orbitals_json(2, 2, True, (np.eye(2), np.eye(2))))
    src.write_text(original)
    with pytest.raises(migrate.MigrationError, match="in place"):
        migrate.convert_file(src, src)
    assert src.read_text() == original


# --------------------------------------------------------------------------- #
# Ground-truth regression tests against real H2/STO-3G files produced by
# qdk-chemistry 1.0.0 (see test_data/migrate/README.md for provenance).
# --------------------------------------------------------------------------- #
_REAL_DATA = pathlib.Path(__file__).parent / "test_data" / "migrate"


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_orbitals_with_basis_set(tmp_path, out_fmt):
    dst = tmp_path / f"h2.orbitals.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_0_0.orbitals.h5", dst)
    orb = Orbitals.from_file(str(dst), out_fmt)
    assert orb.has_basis_set()
    assert orb.get_num_molecular_orbitals() == 2
    coeff = np.asarray(spin_channel_matrix(orb.coefficients(), axes.alpha()))
    assert abs(coeff[0, 0] - -0.5488422751996661) < 1e-9
    assert abs(coeff[0, 1] - 1.2124519189832008) < 1e-9


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_hamiltonian(tmp_path, out_fmt):
    dst = tmp_path / f"h2.hamiltonian.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_0_0.hamiltonian.h5", dst)
    ham = Hamiltonian.from_file(str(dst), out_fmt)
    assert ham.get_container_type() == "canonical_four_center"
    assert abs(ham.get_core_energy() - 0.7151043385729731) < 1e-9
    one_body = np.asarray(ham.get_one_body_integrals()[0])
    assert abs(one_body[0, 0] - -1.2533097870990613) < 1e-9
    aaaa = np.asarray(ham.get_two_body_integrals()[0]).ravel()
    assert np.allclose(aaaa[:4], [0.67475592814505, 0.0, 0.0, 0.6637114001724023], atol=1e-9)


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_cholesky_to_four_center(tmp_path, out_fmt):
    # The v1 cholesky container stored the full four-center two-body tensor (not
    # MO three-center vectors), so it migrates to a four-center container.
    dst = tmp_path / f"chol.hamiltonian.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_1_0_chol.hamiltonian.h5", dst)
    ham = Hamiltonian.from_file(str(dst), out_fmt)
    assert ham.get_container_type() == "canonical_four_center"
    assert abs(ham.get_core_energy() - 0.7151043385729731) < 1e-9
    assert abs(np.asarray(ham.get_one_body_integrals()[0])[0, 0] - -1.2533097870990613) < 1e-9
    aaaa = np.asarray(ham.get_two_body_integrals()[0]).ravel()
    assert np.allclose(aaaa[:4], [0.6747559281450501, 0.0, 0.0, 0.6637114001724024], atol=1e-9)


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_sparse(tmp_path, out_fmt):
    dst = tmp_path / f"sparse.hamiltonian.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_1_0_sparse.hamiltonian.h5", dst)
    ham = Hamiltonian.from_file(str(dst), out_fmt)
    assert ham.get_container_type() == "sparse"
    assert abs(ham.get_core_energy() - 0.5) < 1e-9
    norb = 4
    two_body = np.asarray(ham.get_two_body_integrals()[0]).reshape(norb, norb, norb, norb)
    assert abs(two_body[0, 0, 0, 0] - 2.0) < 1e-9
    assert abs(two_body[1, 1, 1, 1] - 2.0) < 1e-9
    one_body = np.asarray(ham.get_one_body_integrals()[0]).reshape(norb, norb)
    assert abs(one_body[0, 1] - 1.0) < 1e-9


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_cas_wavefunction_rdms(tmp_path, out_fmt):
    dst = tmp_path / f"h2_cas.wavefunction.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_0_0_cas_rdm.wavefunction.h5", dst)
    wf = Wavefunction.from_file(str(dst), out_fmt)
    assert wf.get_container_type() == "state_vector"
    aaaa, aabb, bbbb = wf.get_active_two_rdm_spin_dependent()
    aaaa, aabb, bbbb = np.asarray(aaaa).ravel(), np.asarray(aabb).ravel(), np.asarray(bbbb).ravel()
    assert np.allclose(aaaa[:4], [-0.7037352358069926, -1.2654214710460525, -0.6232744625373522, 0.0413259793472436])
    assert np.allclose(aabb[:4], [0.9034701816518086, 0.09401229776087457, -0.7434992493538084, -0.9217253762584194])
    # Closed-shell file omits the beta channels; they alias the alpha channels.
    assert np.allclose(bbbb, aaaa)
    oaa, obb = wf.get_active_one_rdm_spin_dependent()
    assert np.allclose(np.asarray(oaa)[0], [0.1257302210933933, -0.1321048632913019])
    assert np.allclose(np.asarray(obb), np.asarray(oaa))


@pytest.mark.parametrize("out_fmt", ["json", "hdf5"])
def test_real_ansatz(tmp_path, out_fmt):
    # Ansatz embeds a Hamiltonian and a Wavefunction; both must be migrated.
    dst = tmp_path / f"h2.ansatz.{'json' if out_fmt == 'json' else 'h5'}"
    migrate.convert_file(_REAL_DATA / "h2_v1_0_0.ansatz.h5", dst)
    ansatz = Ansatz.from_file(str(dst), out_fmt)
    assert ansatz.get_wavefunction().get_container_type() == "state_vector"
    one_body = np.asarray(ansatz.get_hamiltonian().get_one_body_integrals()[0])
    assert abs(one_body[0, 0] - -1.2533097870990613) < 1e-9


def test_cas_restricted_rdm_only_alpha(tmp_path):
    # A closed-shell CAS file stores only the alpha/opposite-spin RDM channels.
    norb = 2
    coeff = np.array([[1.0, 0.2], [0.0, 0.9]])
    orb = _old_orbitals_json(norb, norb, True, (coeff, coeff), active=[0, 1])
    one_aa = np.array([[1.0, 0.1], [0.1, 0.5]])
    t_aaaa = np.arange(16, dtype=float)
    t_aabb = np.arange(16, dtype=float) + 50
    container = {
        "version": "0.1.0",
        "container_type": "cas",
        "wavefunction_type": "self_dual",
        "is_complex": False,
        "coefficients": [0.9, 0.1],
        "configuration_set": {"orbitals": orb, "configurations": [_config("ud"), _config("du")]},
        "rdms": {
            "is_one_rdm_aa_complex": False,
            "one_rdm_aa": one_aa.tolist(),
            "is_two_rdm_aaaa_complex": False,
            "two_rdm_aaaa": t_aaaa.tolist(),
            "is_two_rdm_aabb_complex": False,
            "two_rdm_aabb": t_aabb.tolist(),
        },
    }
    src = tmp_path / "r.wavefunction.json"
    dst = tmp_path / "r_new.wavefunction.json"
    src.write_text(json.dumps({"version": "0.1.0", "container_type": "cas", "container": container}))
    migrate.convert_file(src, dst)
    wf = Wavefunction.from_json_file(str(dst))
    aaaa, aabb, bbbb = wf.get_active_two_rdm_spin_dependent()
    assert np.allclose(np.asarray(aaaa).ravel(), t_aaaa)
    assert np.allclose(np.asarray(aabb).ravel(), t_aabb)
    assert np.allclose(np.asarray(bbbb).ravel(), t_aaaa)  # beta aliases alpha


# --------------------------------------------------------------------------- #
# Regression tests for PR review fixes: reject already-migrated inputs and read
# the determinant orbital capacity / statistics from the stored HDF5 attributes.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("fixture", "type_token"),
    [
        ("h2_v1_0_0.orbitals.h5", "orbitals"),
        ("h2_v1_0_0.hamiltonian.h5", "hamiltonian"),
        ("h2_v1_0_0_cas_rdm.wavefunction.h5", "wavefunction"),
        ("h2_v1_0_0.ansatz.h5", "ansatz"),
    ],
)
def test_already_v2_input_raises(tmp_path, fixture, type_token):
    v2_file = tmp_path / f"v2.{type_token}.json"
    migrate.convert_file(_REAL_DATA / fixture, v2_file)
    with pytest.raises(migrate.MigrationError):
        migrate.convert_file(v2_file, tmp_path / f"again.{type_token}.json")


def test_already_v2_wavefunction_does_not_drop_rdms(tmp_path):
    # The current wavefunction schema renamed the active-RDM fields; re-running the
    # converter on an already-migrated file would silently drop them, so it must fail fast.
    v2_file = tmp_path / "v2.wavefunction.json"
    migrate.convert_file(_REAL_DATA / "h2_v1_0_0_cas_rdm.wavefunction.h5", v2_file)
    assert "rdms" in json.loads(v2_file.read_text())["container"]
    with pytest.raises(migrate.MigrationError, match="current serialization version"):
        migrate.convert_file(v2_file, tmp_path / "again.wavefunction.json")


def test_sd_determinant_capacity_read_from_attribute(tmp_path):
    # "ud0000" (6 orbitals) packs into 2 bytes; inferring capacity as bytes * 4
    # would over-decode to 8 modes. The orbital_capacity attribute is authoritative.
    path = tmp_path / "det.h5"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("configuration", data=np.array([0x09, 0x00], dtype=np.uint8))
        dataset.attrs["orbital_capacity"] = 6
    with h5py.File(path, "r") as handle:
        decoded = _wavefunction._decode_configuration_dataset(handle["configuration"])
    assert decoded["configuration"] == "ud0000"


def test_sd_determinant_spinless_bits_per_mode(tmp_path):
    # A spinless determinant stores bits_per_mode=1; the decoder must honor it.
    path = tmp_path / "det.h5"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("configuration", data=np.array([0b00000101], dtype=np.uint8))
        dataset.attrs["orbital_capacity"] = 3
        dataset.attrs["bits_per_mode"] = 1
    with h5py.File(path, "r") as handle:
        decoded = _wavefunction._decode_configuration_dataset(handle["configuration"])
    assert decoded["bits_per_mode"] == 1
    assert decoded["configuration"] == "101"


# --------------------------------------------------------------------------- #
# The migration is keyed point-by-point on each object's serialization version
# (not the release): an unknown source version is rejected, and a chain that
# terminates at a version the installed library does not accept fails fast.
# --------------------------------------------------------------------------- #
def test_unknown_source_version_rejected(tmp_path):
    doc = _old_orbitals_json(2, 2, True, (np.eye(2), np.eye(2)))
    doc["version"] = "0.9.0"
    src = tmp_path / "x.orbitals.json"
    src.write_text(json.dumps(doc))
    with pytest.raises(migrate.MigrationError, match="No migration step is registered"):
        migrate.convert_file(src, tmp_path / "y.orbitals.json")


def test_library_anchor_requires_step_to_current_schema(tmp_path, monkeypatch):
    # Simulate the serialization version being bumped without a matching step:
    # the chain ends at a version the installed library rejects, so the anchor
    # must fail fast and point at the STEPS table.
    def to_unsupported(old):
        new = _orbitals.to_new_json(old)
        new["version"] = "9.9.0"
        return new

    monkeypatch.setattr(_orbitals, "STEPS", {"0.1.0": ("9.9.0", to_unsupported)})
    src = tmp_path / "x.orbitals.json"
    src.write_text(json.dumps(_old_orbitals_json(2, 2, True, (np.eye(2), np.eye(2)))))
    with pytest.raises(migrate.MigrationError, match="register the next step"):
        migrate.convert_file(src, tmp_path / "y.orbitals.json")


# --------------------------------------------------------------------------- #
# BasisSet 0.1.0 stored each atom's local ECP term at its highest angular
# momentum; the current version labels it OrbitalType.UL. Older basis sets load
# with that relabeling applied, and migration rewrites them wherever embedded.
# --------------------------------------------------------------------------- #
_ANGULAR_MOMENTUM = "spdfghi"
_ECP_BASIS = ("def2-svp", ["H", "I"], [[0.0, 0.0, 0.0], [0.0, 0.0, 3.04]])
# The I and Ce ECPs have different highest angular momenta.
_TWO_ECP_BASIS = ("def2-svp", ["I", "Ce"], [[0.0, 0.0, 0.0], [0.0, 0.0, 5.5]])
_ALL_ELECTRON_BASIS = ("sto-3g", ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
_TEST_DATA = pathlib.Path(__file__).parent / "test_data"


def _library_basis(spec):
    name, symbols, coordinates = spec
    return BasisSet.from_basis_name(name, Structure(symbols, np.array(coordinates)))


def _basis_summary(basis):
    shells = [
        (s.atom_index, int(s.orbital_type), list(s.exponents), list(s.coefficients), list(s.rpowers))
        for s in [*basis.get_shells(), *basis.get_ecp_shells()]
    ]
    return basis.get_name(), basis.get_ecp_name(), list(basis.get_ecp_electrons()), shells


def _embedded_basis(obj):
    return (obj if isinstance(obj, Orbitals) else obj.get_orbitals()).get_basis_set()


def _reloaded(obj, path, fmt):
    """Return ``obj`` after a round trip through the current serializer."""
    obj.to_file(str(path), fmt)
    return type(obj).from_file(str(path), fmt)


def _ecp_orbitals():
    library = _library_basis(_ECP_BASIS)
    return Orbitals(np.eye(library.get_num_atomic_orbitals()), None, None, library)


def _to_pre_ul_json(basis):
    for atom in basis["atoms"]:
        shells = atom.get("ecp_shells", [])
        semilocal = [_ANGULAR_MOMENTUM.index(s["orbital_type"]) for s in shells if s["orbital_type"] != "ul"]
        for shell in shells:
            if shell["orbital_type"] == "ul":
                shell["orbital_type"] = _ANGULAR_MOMENTUM[max(semilocal) + 1]
    basis["version"] = "0.1.0"


def _to_pre_ul_group(group):
    if "ecp_shells" in group:
        atoms = group["ecp_shells/atom_indices"][()]
        types = group["ecp_shells/orbital_types"][()]
        for atom in np.unique(atoms):
            on_atom = atoms == atom
            types[on_atom & (types == -1)] = types[on_atom & (types != -1)].max() + 1
        group["ecp_shells/orbital_types"][...] = types
    group.attrs.modify("version", "0.1.0")


def _write_pre_ul(obj, path, fmt):
    """Write ``obj`` with every basis set in it as version 0.1.0 stored it."""
    obj.to_file(str(path), fmt)
    if fmt == "json":

        def downgrade(node):
            if isinstance(node.get("basis_set"), dict):
                _to_pre_ul_json(node["basis_set"])
            return node

        doc = json.loads(path.read_text(), object_hook=downgrade)
        if isinstance(obj, BasisSet):
            _to_pre_ul_json(doc)
        path.write_text(json.dumps(doc))
        return
    with h5py.File(path, "r+") as handle:
        names = []
        handle.visit(lambda name: names.append(name) if name.rpartition("/")[2] == "basis_set" else None)
        for name in names:
            _to_pre_ul_group(handle[name])


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
@pytest.mark.parametrize(
    "spec", [_ECP_BASIS, _TWO_ECP_BASIS, _ALL_ELECTRON_BASIS], ids=["ecp", "two_ecp_atoms", "all_electron"]
)
def test_basis_set(tmp_path, fmt, spec):
    library = _library_basis(spec)
    ext = "json" if fmt == "json" else "h5"
    src = tmp_path / f"old.basis_set.{ext}"
    _write_pre_ul(library, src, fmt)

    dst = tmp_path / f"new.basis_set.{ext}"
    migrate.convert_file(src, dst)
    expected = _reloaded(library, tmp_path / f"current.basis_set.{ext}", fmt)
    assert _basis_summary(BasisSet.from_file(str(dst), fmt)) == _basis_summary(expected)
    assert _basis_summary(BasisSet.from_file(str(src), fmt)) == _basis_summary(expected)
    with pytest.raises(migrate.MigrationError, match="current serialization version"):
        migrate.convert_file(dst, tmp_path / f"again.basis_set.{ext}")


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
def test_basis_set_already_ul(tmp_path, fmt):
    # Version 0.1.0 files from the PySCF import already label the local term UL.
    library = _library_basis(_ECP_BASIS)
    ext = "json" if fmt == "json" else "h5"
    src = tmp_path / f"old.basis_set.{ext}"
    library.to_file(str(src), fmt)
    if fmt == "json":
        src.write_text(json.dumps({**json.loads(src.read_text()), "version": "0.1.0"}))
    else:
        with h5py.File(src, "r+") as handle:
            handle["basis_set"].attrs.modify("version", "0.1.0")

    dst = tmp_path / f"new.basis_set.{ext}"
    migrate.convert_file(src, dst)
    expected = _basis_summary(_reloaded(library, tmp_path / f"current.basis_set.{ext}", fmt))
    assert _basis_summary(BasisSet.from_file(str(dst), fmt)) == expected
    assert _basis_summary(BasisSet.from_file(str(src), fmt)) == expected


@pytest.mark.parametrize("fmt", ["json", "hdf5"])
@pytest.mark.parametrize(
    ("load", "type_token"),
    [
        (_ecp_orbitals, "orbitals"),
        (lambda: Hamiltonian.from_json_file(str(_TEST_DATA / "ethylene_4e4o_2det.hamiltonian.json")), "hamiltonian"),
        (
            lambda: Wavefunction.from_hdf5_file(str(_TEST_DATA / "ozone_sparse_ci_wavefunction.wavefunction.h5")),
            "wavefunction",
        ),
    ],
    ids=["orbitals", "hamiltonian", "wavefunction"],
)
def test_basis_set_in_current_file(tmp_path, fmt, load, type_token):
    # The enclosing schema is current; only the embedded basis set is old.
    obj = load()
    data_class = type(obj)
    ext = "json" if fmt == "json" else "h5"
    src = tmp_path / f"old.{type_token}.{ext}"
    _write_pre_ul(obj, src, fmt)

    dst = tmp_path / f"new.{type_token}.{ext}"
    migrate.convert_file(src, dst)
    expected = _basis_summary(_embedded_basis(_reloaded(obj, tmp_path / f"current.{type_token}.{ext}", fmt)))
    assert _basis_summary(_embedded_basis(data_class.from_file(str(dst), fmt))) == expected
    assert _basis_summary(_embedded_basis(data_class.from_file(str(src), fmt))) == expected
    with pytest.raises(migrate.MigrationError):
        migrate.convert_file(dst, tmp_path / f"again.{type_token}.{ext}")


def test_basis_set_in_v1_orbitals(tmp_path):
    library = _library_basis(_ECP_BASIS)
    nao = library.get_num_atomic_orbitals()
    basis_file = tmp_path / "old.basis_set.json"
    _write_pre_ul(library, basis_file, "json")
    doc = _old_orbitals_json(nao, nao, True, (np.eye(nao), np.eye(nao)))
    doc["basis_set"] = json.loads(basis_file.read_text())
    src = tmp_path / "old.orbitals.json"
    src.write_text(json.dumps(doc))

    dst = tmp_path / "new.orbitals.json"
    migrate.convert_file(src, dst)
    expected = _reloaded(library, tmp_path / "current.basis_set.json", "json")
    assert _basis_summary(Orbitals.from_json_file(str(dst)).get_basis_set()) == _basis_summary(expected)
