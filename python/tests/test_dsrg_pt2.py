"""Tests for the DSRG-PT2 effective Hamiltonian constructor."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import functools
from types import SimpleNamespace

import numpy as np
import pytest

from qdk_chemistry import algorithms
from qdk_chemistry.algorithms import (
    EffectiveHamiltonianConstructor,
    QdkDsrgPT2Constructor,
)
from qdk_chemistry.constants import ANGSTROM_TO_BOHR
from qdk_chemistry.data import (
    CanonicalFourCenterHamiltonianContainer,
    Configuration,
    Hamiltonian,
    MajoranaMapping,
    ModelOrbitals,
    Orbitals,
    StateVectorContainer,
    Structure,
    Wavefunction,
)
from qdk_chemistry.data.symmetry import SymmetryLabel, axes, spin_index_set

from .reference_tolerances import ci_energy_tolerance

_TYPE = "effective_hamiltonian_constructor"

_FORTE_CASES = {
    "h8": ((0, 1.0, 2.4, 3.3, 4.7, 5.8, 7.1, 8.2), 1, (0, 1), (2, 3, 4, 5)),
    "h7": ((0, 1.0, 2.4, 3.3, 4.7, 5.8, 7.1), 2, (0, 1), (2, 3, 4)),
}

_WATER = Structure(
    ["O", "H", "H"],
    np.array(
        [
            [0.0, -0.0757918436, 0.0],
            [0.866811829, 0.6014357793, 0.0],
            [-0.866811829, 0.6014357793, 0.0],
        ]
    )
    * ANGSTROM_TO_BOHR,
)


@pytest.fixture(scope="module")
def water_window():
    """Water/STO-3G with a CAS(2e,2o) reference and a Hamiltonian over ``P`` plus one orbital."""
    alpha = SymmetryLabel([axes.alpha()])
    _, wfn_hf = algorithms.create("scf_solver").run(_WATER, 0, 1, "sto-3g")
    orbitals = wfn_hf.get_orbitals()
    norb = orbitals.get_num_molecular_orbitals()

    selector = algorithms.create("active_space_selector", "qdk_valence")
    selector.settings().set("num_active_electrons", 2)
    selector.settings().set("num_active_orbitals", 2)
    reference = selector.run(wfn_hf)

    ref_orbs = reference.get_orbitals()
    kept = [int(i) for i in ref_orbs.active_indices().indices(alpha)]
    core = [int(i) for i in ref_orbs.inactive_indices().indices(alpha)]
    used = set(kept) | set(core)
    window = sorted([*kept, next(i for i in range(norb) if i not in used)])

    window_orbitals = Orbitals(
        orbitals.coefficients().block([alpha, alpha]),
        orbitals.energies().block([alpha]),
        None,
        orbitals.get_basis_set(),
        active_indices=spin_index_set(norb, window, window),
        inactive_indices=spin_index_set(norb, core, core),
    )
    h_window = algorithms.create("hamiltonian_constructor").run(window_orbitals)
    return SimpleNamespace(
        wfn=wfn_hf,
        reference=reference,
        hamiltonian=h_window,
        kept_space=spin_index_set(norb, kept, kept),
        window_space=spin_index_set(norb, window, window),
        kept_in_window=[window.index(i) for i in kept],
        kept=kept,
        core=core,
    )


def _spin_indices(index_set):
    """Alpha and beta orbital indices of an index set."""
    return [list(index_set.indices(SymmetryLabel([spin]))) for spin in (axes.alpha(), axes.beta())]


def _model_window(n=6, seed=1):
    """Restricted model Hamiltonian over ``n`` orbitals, all of them active."""
    rng = np.random.default_rng(seed)
    h = rng.normal(scale=0.05, size=(n, n))
    h = h + h.T + np.diag(np.linspace(-2, 2, n))
    g = rng.normal(scale=0.02, size=(n,) * 4)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    for p in range(n):
        for q in range(n):
            g[p, p, q, q] += 0.3
    orbitals = ModelOrbitals(spin_index_set(n, range(n), range(n)))
    return Hamiltonian(CanonicalFourCenterHamiltonianContainer(h, g.ravel(), orbitals, 0.0, np.empty((0, 0))))


def _two_orbital_reference(coefficients, n=6):
    """CAS(2,2) reference over orbitals 1 and 2 with orbital 0 as core, with exact 1- and 2-RDMs."""
    c = np.asarray(coefficients, dtype=float)
    c0, c1, c2, c3 = c  # ("20", "ud", "du", "02")
    orbitals = ModelOrbitals(spin_index_set(n, [1, 2], [1, 2]), spin_index_set(n, [0], [0]))
    configurations = [Configuration.from_spin_half_string(d) for d in ("20", "ud", "du", "02")]
    # Exact spin-dependent 1- and 2-RDMs for c0|20> + c1|ud> + c2|du> + c3|02> in chemist order.
    one_a = np.array([[c0 * c0 + c1 * c1, c0 * c2 + c1 * c3], [c0 * c2 + c1 * c3, c2 * c2 + c3 * c3]])
    one_b = np.array([[c0 * c0 + c2 * c2, c0 * c1 + c2 * c3], [c0 * c1 + c2 * c3, c1 * c1 + c3 * c3]])
    two_aa = np.zeros((2, 2, 2, 2))
    two_bb = np.zeros((2, 2, 2, 2))
    two_ab = np.zeros((2, 2, 2, 2))
    # Ket actions a_s,b a_q,a on (20, ud, du, 02):
    # q=0,s=0 -> c0; q=0,s=1 -> c1; q=1,s=0 -> c2; q=1,s=1 -> c3.
    amp = np.array([[c0, c1], [c2, c3]])
    for p in range(2):
        for r in range(2):
            for q in range(2):
                for s in range(2):
                    two_ab[p, q, r, s] = amp[p, r] * amp[q, s]
    return Wavefunction(
        StateVectorContainer(
            c,
            configurations,
            orbitals,
            None,
            one_a,
            one_b,
            None,
            two_aa.ravel(),
            two_ab.ravel(),
            two_bb.ravel(),
        )
    )


@functools.cache
def _forte_reference_setup(name: str):
    """Run restricted SCF and CASCI in STO-3G for a Forte reference system."""
    zs, mult, core, active = _FORTE_CASES[name]
    xyz = f"{len(zs)}\n{name}\n" + "\n".join(f"H 0 0 {z}" for z in zs) + "\n"
    _, hf = algorithms.create("scf_solver", scf_type="restricted").run(Structure.from_xyz(xyz), 0, mult, "sto-3g")
    orbitals = hf.get_orbitals()
    nmo = orbitals.get_num_molecular_orbitals()
    alpha = SymmetryLabel([axes.alpha()])
    cas_orbs = Orbitals(
        orbitals.coefficients().block([alpha, alpha]),
        orbitals.energies().block([alpha]),
        None,
        orbitals.get_basis_set(),
        active_indices=spin_index_set(nmo, active, active),
        inactive_indices=spin_index_set(nmo, core, core),
    )
    na, nb = hf.get_total_num_electrons()
    mc = algorithms.create("multi_configuration_calculator", "macis_cas")
    mc.settings().set("calculate_one_rdm", True)
    mc.settings().set("calculate_two_rdm", True)
    _, ref = mc.run(algorithms.create("hamiltonian_constructor").run(cas_orbs), na - len(core), nb - len(core))
    return nmo, core, active, algorithms.create("hamiltonian_constructor").run(orbitals), ref


class TestDsrgPT2Constructor:
    """Coverage of the qdk_dsrg_pt2 effective Hamiltonian constructor."""

    def test_direct_construction(self):
        """The concrete class constructs directly."""
        constructor = QdkDsrgPT2Constructor()
        assert isinstance(constructor, EffectiveHamiltonianConstructor)
        assert constructor.name() == "qdk_dsrg_pt2"

    def test_settings_knobs(self):
        """flow_parameter exposes its default and is settable."""
        constructor = algorithms.create(_TYPE, "qdk_dsrg_pt2")
        settings = constructor.settings()
        assert settings.get("flow_parameter") == pytest.approx(0.5)

        settings.set("flow_parameter", 0.2)
        assert constructor.settings().get("flow_parameter") == pytest.approx(0.2)

    def test_full_window_spanning_reference_core(self):
        """Downfold a full-orbital window (the natural ``ham.run(orbitals)`` path).

        The core orbitals are reference core but lie inside ``W``, so the
        downfold folds them itself instead of inheriting them from the window
        Hamiltonian, whose own inactive set is empty here. They must still come
        back labelled inactive, exactly once each.
        """
        alpha = SymmetryLabel([axes.alpha()])
        _, wfn_hf = algorithms.create("scf_solver").run(_WATER, 0, 1, "sto-3g")

        selector = algorithms.create("active_space_selector", "qdk_valence")
        selector.settings().set("num_active_electrons", 2)
        selector.settings().set("num_active_orbitals", 2)
        reference = selector.run(wfn_hf)

        ref_orbs = reference.get_orbitals()
        active = [int(i) for i in ref_orbs.active_indices().indices(alpha)]
        core = [int(i) for i in ref_orbs.inactive_indices().indices(alpha)]

        # window over the full orbital set (spans the reference core)
        h_full = algorithms.create("hamiltonian_constructor").run(wfn_hf.get_orbitals())
        # P == reference active space: pass its index set straight through
        h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(
            reference, h_full, ref_orbs.active_indices()
        )  # must not raise

        assert isinstance(h_eff, Hamiltonian)
        emitted = h_eff.get_orbitals()
        assert list(emitted.active_indices().indices(alpha)) == active
        assert list(emitted.inactive_indices().indices(alpha)) == core

    def test_empty_external_space_is_the_identity(self, water_window):
        """Keeping the whole window leaves nothing to fold, so the integrals come back unchanged."""
        case = water_window
        h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(case.reference, case.hamiltonian, case.window_space)

        assert h_eff.get_core_energy() == pytest.approx(case.hamiltonian.get_core_energy(), abs=1e-10)
        one_body, _ = h_eff.get_one_body_integrals()
        window_one_body, _ = case.hamiltonian.get_one_body_integrals()
        np.testing.assert_allclose(one_body, window_one_body, atol=1e-10)
        np.testing.assert_allclose(
            h_eff.get_two_body_integrals()[0], case.hamiltonian.get_two_body_integrals()[0], atol=1e-10
        )

    def test_zero_flow_returns_bare_operator_over_p(self, water_window):
        """flow_parameter=0 disables the DSRG transformation and returns the bare operator over P."""
        case = water_window
        downfolder = algorithms.create(_TYPE, "qdk_dsrg_pt2")
        downfolder.settings().set("flow_parameter", 0.0)
        h_eff = downfolder.run(case.reference, case.hamiltonian, case.kept_space)

        kept = case.kept_in_window
        window_one_body, _ = case.hamiltonian.get_one_body_integrals()
        window_norb = window_one_body.shape[0]
        bare_h1 = window_one_body[np.ix_(kept, kept)]
        bare_h2 = np.asarray(case.hamiltonian.get_two_body_integrals()[0]).reshape((window_norb,) * 4)
        bare_h2 = bare_h2[np.ix_(kept, kept, kept, kept)].reshape(-1)

        assert h_eff.get_core_energy() == pytest.approx(case.hamiltonian.get_core_energy(), abs=1e-12)
        np.testing.assert_allclose(h_eff.get_one_body_integrals()[0], bare_h1, atol=1e-12)
        np.testing.assert_allclose(h_eff.get_two_body_integrals()[0], bare_h2, atol=1e-12)

    def test_downfold_dresses_the_two_body_block_and_keeps_four_fold_symmetry(self, water_window):
        """The dressing is nonzero, hermitian, and -- as documented -- not 8-fold symmetric."""
        case = water_window
        h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(case.reference, case.hamiltonian, case.kept_space)

        kept = case.kept_in_window
        n = len(kept)
        window_one_body, _ = case.hamiltonian.get_one_body_integrals()
        window_norb = window_one_body.shape[0]
        g = np.asarray(h_eff.get_two_body_integrals()[0]).reshape(n, n, n, n)
        window_g = np.asarray(case.hamiltonian.get_two_body_integrals()[0])
        assert window_g.size == window_norb**4
        bare = window_g.reshape((window_norb,) * 4)
        bare = bare[np.ix_(kept, kept, kept, kept)]

        assert np.abs(g - bare).max() > 1e-6, "the downfold must actually dress the kept space"
        np.testing.assert_allclose(g, g.transpose(1, 0, 3, 2), atol=1e-10)  # hermiticity
        np.testing.assert_allclose(g, g.transpose(2, 3, 0, 1), atol=1e-10)  # electron exchange
        # The bra swap of a genuine Coulomb integral does not survive the commutator, so
        # consumers reading only the 8-fold-unique elements get a different operator.
        assert np.abs(g - g.transpose(1, 0, 2, 3)).max() > 1e-6

    def test_downfolded_hamiltonian_round_trips_through_json(self, water_window, tmp_path):
        """The folded core is inactive without an inactive Fock matrix, and still loads from JSON."""
        case = water_window
        h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(case.reference, case.hamiltonian, case.kept_space)
        assert list(h_eff.get_orbitals().inactive_indices().indices(SymmetryLabel([axes.alpha()])))
        filename = str(tmp_path / "downfolded.hamiltonian.json")
        h_eff.to_json_file(filename)
        loaded = Hamiltonian.from_json_file(filename)
        assert loaded.get_core_energy() == pytest.approx(h_eff.get_core_energy(), abs=1e-12)
        np.testing.assert_allclose(loaded.get_one_body_integrals()[0], h_eff.get_one_body_integrals()[0], atol=1e-12)
        np.testing.assert_allclose(loaded.get_two_body_integrals()[0], h_eff.get_two_body_integrals()[0], atol=1e-12)

    def test_rejects_non_finite_flow_parameter(self, water_window):
        """A non-finite flow parameter must fail loudly rather than silently selecting the bare path."""
        case = water_window
        downfolder = algorithms.create(_TYPE, "qdk_dsrg_pt2")
        downfolder.settings().set("flow_parameter", float("nan"))
        with pytest.raises((ValueError, RuntimeError)):
            downfolder.run(case.reference, case.hamiltonian, case.kept_space)

    def test_rejects_non_finite_hamiltonian(self, water_window):
        """Non-finite integrals and core energies are rejected at the boundary."""
        case = water_window
        one_body, _ = case.hamiltonian.get_one_body_integrals()
        two_body = np.array(case.hamiltonian.get_two_body_integrals()[0])

        def downfold(integrals, core_energy):
            container = CanonicalFourCenterHamiltonianContainer(
                one_body, integrals, case.hamiltonian.get_orbitals(), core_energy, np.empty((0, 0))
            )
            return algorithms.create(_TYPE, "qdk_dsrg_pt2").run(case.reference, Hamiltonian(container), case.kept_space)

        with pytest.raises(ValueError, match="finite"):
            downfold(two_body, np.nan)
        two_body[0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            downfold(two_body, case.hamiltonian.get_core_energy())

    @pytest.mark.parametrize(
        ("system", "restricted", "unrelaxed", "relaxed"),
        [
            pytest.param("h8", True, -4.3049793164, -4.3057141518, id="h8-singlet"),
            pytest.param("h7", True, -3.7014363905, -3.7016356502, id="h7-doublet-restricted"),
            pytest.param("h7", False, -3.7008769723, -3.7010746205, id="h7-doublet-unrestricted"),
        ],
    )
    def test_matches_forte_reference(self, system: str, restricted: bool, unrelaxed: float, relaxed: float):
        """Unrelaxed and relaxed DSRG-MRPT2 energies (without lambda_3) agree with Forte."""
        nmo, core, active, h_win, ref = _forte_reference_setup(system)
        target = spin_index_set(nmo, active, active, equivalent=restricted)
        if not restricted:
            h1, _ = h_win.get_one_body_integrals()
            eri, _, _ = h_win.get_two_body_integrals()
            empty = np.empty((0, 0))
            win_orbs = ModelOrbitals(spin_index_set(nmo, range(nmo), range(nmo), equivalent=False))
            cas_orbs = ModelOrbitals(target, spin_index_set(nmo, core, core, equivalent=False))
            h_win = Hamiltonian(
                CanonicalFourCenterHamiltonianContainer(
                    h1, h1, eri, eri, eri, win_orbs, h_win.get_core_energy(), empty, empty
                )
            )
            one_a, one_b = ref.get_active_one_rdm_spin_dependent()
            two_aa, two_ab, two_bb = ref.get_active_two_rdm_spin_dependent()
            ref = Wavefunction(
                StateVectorContainer(
                    ref.get_coefficients(),
                    ref.get_active_determinants(),
                    cas_orbs,
                    None,
                    one_a,
                    one_b,
                    None,
                    two_aa,
                    two_ab,
                    two_bb,
                )
            )

        effective = algorithms.create(_TYPE, "qdk_dsrg_pt2", flow_parameter=0.5).run(ref, h_win, target)
        assert effective.is_restricted() == restricted

        m = len(active)
        ci = np.asarray(ref.get_coefficients(), dtype=float)
        bits = [
            sum(((ch in "u2") << p) | ((ch in "d2") << (m + p)) for p, ch in enumerate(det.to_string()))
            for det in ref.get_active_determinants()
        ]
        qubits = algorithms.create("qubit_mapper", "qdk", threshold=0.0).run(
            effective, MajoranaMapping.jordan_wigner(2 * m)
        )
        matrix = qubits.to_matrix()[np.ix_(bits, bits)].real + effective.get_core_energy() * np.eye(len(bits))
        # Independent QDK and Psi4 SCF engines differ by ~5e-9 Ha from integral/unit tolerances.
        assert float(ci @ matrix @ ci) == pytest.approx(unrelaxed, abs=10 * ci_energy_tolerance)
        assert float(np.linalg.eigvalsh(matrix)[0]) == pytest.approx(relaxed, abs=10 * ci_energy_tolerance)

    @pytest.mark.parametrize(("gap", "flow"), [(0.0, 0.5), (1e-12, 0.5), (0.2, 0.0), (0.2, 1e6)])
    def test_two_level_regularizer(self, gap, flow):
        """An isolated one-electron transition has an analytic damped second-order shift."""
        kept = spin_index_set(2, [0], [0])
        ref = Wavefunction(StateVectorContainer(Configuration.from_spin_half_string("u"), ModelOrbitals(kept)))
        h = np.array([[0, 0.25], [0.25, gap]])
        window = Hamiltonian(
            CanonicalFourCenterHamiltonianContainer(
                h, np.zeros(16), ModelOrbitals(spin_index_set(2, [0, 1], [0, 1])), 0.0, np.empty((0, 0))
            )
        )
        alg = QdkDsrgPT2Constructor()
        alg.settings().set("flow_parameter", flow)
        result = alg.run(ref, window, kept)
        expected = 0.0 if gap == 0 else 0.25**2 * np.expm1(-2 * flow * gap**2) / gap
        assert result.get_one_body_integrals()[0][0, 0] + result.get_core_energy() == pytest.approx(expected, abs=1e-15)

    def test_embeds_reference_orbitals_and_rejects_correlated_folding(self, water_window):
        """``A_ref ⊂ P`` embeds the reference virtual orbital, and folding a correlated orbital is rejected."""
        alpha = SymmetryLabel([axes.alpha()])
        extended = QdkDsrgPT2Constructor().run(
            water_window.reference, water_window.hamiltonian, water_window.window_space
        )
        assert _spin_indices(extended.get_orbitals().active_indices()) == _spin_indices(water_window.window_space)
        assert list(extended.get_orbitals().inactive_indices().indices(alpha)) == water_window.core
        assert extended.get_core_energy() == pytest.approx(water_window.hamiltonian.get_core_energy(), abs=1e-12)
        np.testing.assert_allclose(
            extended.get_one_body_integrals()[0],
            water_window.hamiltonian.get_one_body_integrals()[0],
            atol=1e-12,
            rtol=0,
        )

        correlated = _two_orbital_reference([0.8, 0.0, 0.0, -0.6])
        with pytest.raises(ValueError, match="correlated or singly occupied"):
            QdkDsrgPT2Constructor().run(correlated, _model_window(), spin_index_set(6, [1], [1]))

    def test_disconnected_closed_shell_pairs(self):
        """Two isolated pair excitations give additive damped MP2 energies and no cross-fragment terms."""
        coupling = 0.2
        for count in (1, 2):
            n = 2 * count
            occ = list(range(0, n, 2))
            kept = spin_index_set(n, occ, occ)
            ref = Wavefunction(
                StateVectorContainer(Configuration.from_spin_half_string("2" * count), ModelOrbitals(kept))
            )
            h = np.diag([-1.0, 0.5 + coupling] * count)
            eri = np.zeros((n,) * 4)
            for i in occ:
                for p, q in ((i, i + 1), (i + 1, i)):
                    for r, s in ((i, i + 1), (i + 1, i)):
                        eri[p, q, r, s] = coupling
            window = Hamiltonian(
                CanonicalFourCenterHamiltonianContainer(
                    h, eri.ravel(), ModelOrbitals(spin_index_set(n, range(n), range(n))), 0.0, np.empty((0, 0))
                )
            )
            result = QdkDsrgPT2Constructor().run(ref, window, kept)
            one = result.get_one_body_integrals()[0]
            two = result.get_two_body_integrals()[1].reshape((count,) * 4)
            if count == 1:
                single_h, single_v = one.item(), two.item()
            np.testing.assert_allclose(one, single_h * np.eye(count), atol=1e-12, rtol=0)
            expected_two = np.zeros_like(two)
            for i in range(count):
                expected_two[i, i, i, i] = single_v
            np.testing.assert_allclose(two, expected_two, atol=1e-12, rtol=0)
            energy = result.get_core_energy() + count * (2 * single_h + single_v)
            assert energy == pytest.approx(count * (-2 + coupling**2 * np.expm1(-9) / 3), abs=1e-12)

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_all_active_preserves_hermitian_operator(self, unrestricted):
        """The identity limit retains fourfold Hermitian tensors without imposing eightfold symmetry."""
        kept = spin_index_set(2, [0, 1], [0, 1], equivalent=not unrestricted)
        basis = ModelOrbitals(kept)
        ref = Wavefunction(StateVectorContainer(Configuration.from_spin_half_string("20"), basis))
        raw = np.arange(16, dtype=float).reshape((2,) * 4) ** 2
        eri = (raw + raw.transpose(2, 3, 0, 1) + raw.transpose(1, 0, 3, 2) + raw.transpose(3, 2, 1, 0)) / 4
        assert np.abs(eri - eri.transpose(1, 0, 2, 3)).max() > 1.0
        empty = np.empty((0, 0))
        container = (
            CanonicalFourCenterHamiltonianContainer(
                np.eye(2), np.eye(2), eri.ravel(), eri.ravel(), 2 * eri.ravel(), basis, 0.75, empty, empty
            )
            if unrestricted
            else CanonicalFourCenterHamiltonianContainer(np.eye(2), eri.ravel(), basis, 0.75, empty)
        )
        result = QdkDsrgPT2Constructor().run(ref, Hamiltonian(container), kept)
        assert result.is_restricted() == (not unrestricted)
        assert result.get_core_energy() == 0.75
        if unrestricted:
            for block, expected in zip(result.get_two_body_integrals(), (eri, eri, 2 * eri), strict=True):
                np.testing.assert_allclose(block, expected.ravel(), atol=1e-12, rtol=0)
        else:
            np.testing.assert_array_equal(result.get_two_body_integrals()[0], eri.ravel())

    def test_restricted_output_does_not_depend_on_the_multiplet_component(self):
        """The M_s = 1 and M_s = 0 components of a triplet give one spin-free operator."""
        orbitals = _two_orbital_reference([1.0, 0.0, 0.0, 0.0]).get_orbitals()
        high_spin = Wavefunction(StateVectorContainer(Configuration.from_spin_half_string("uu"), orbitals))
        zero = _two_orbital_reference(np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2))
        triplet, m_zero = (
            QdkDsrgPT2Constructor().run(reference, _model_window(), spin_index_set(6, [1, 2], [1, 2]))
            for reference in (high_spin, zero)
        )
        assert triplet.is_restricted()
        assert m_zero.is_restricted()
        assert m_zero.get_core_energy() == pytest.approx(triplet.get_core_energy(), abs=1e-12)
        np.testing.assert_allclose(m_zero.get_one_body_integrals()[0], triplet.get_one_body_integrals()[0], atol=1e-12)
        np.testing.assert_allclose(m_zero.get_two_body_integrals()[0], triplet.get_two_body_integrals()[0], atol=1e-12)

    def test_open_shell_reference_on_restricted_orbitals(self, water_window):
        """An open-shell reference on restricted MO orbitals gives a restricted operator over ``p_indices``."""
        case = water_window
        orbitals = case.reference.get_orbitals()
        reference = Wavefunction(StateVectorContainer(Configuration.from_spin_half_string("2u"), orbitals))
        h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(reference, case.hamiltonian, case.kept_space)

        assert h_eff.is_restricted()
        emitted = h_eff.get_orbitals()
        assert _spin_indices(emitted.active_indices()) == _spin_indices(case.kept_space)
        assert list(emitted.inactive_indices().indices(SymmetryLabel([axes.alpha()]))) == case.core

    def test_matches_independent_values_when_the_reference_density_is_not_semicanonical(self):
        """Excited determinants whose semicanonical 1-RDM is not diagonal exercise the singles' active-space correction.

        The expected values come from an independent evaluation of P(H + [H~, A]/2)P in the full Fock space
        (Li & Evangelista 2015, eqs. 35-39), less its reference-normal-ordered three-body part.
        """
        n, p = 5, [1, 2, 3]
        idx = np.arange(n)
        one_body = np.diag(np.linspace(-2.0, 1.4, n)) + 0.04 * np.cos(np.add.outer(idx, idx))
        factors = 0.25 * np.sin(
            1.0 + np.arange(4)[:, None, None] + 0.7 * np.add.outer(idx, idx) + 0.3 * np.multiply.outer(idx, idx)
        )
        two_body = np.einsum("lpq,lrs->pqrs", factors, factors).ravel()
        empty = np.empty((0, 0))
        closed_shell = [
            [-1.351189221109, -0.337193172810, -0.172398121086],
            [-0.337193172810, -0.709598435596, 0.059747549607],
            [-0.172398121086, 0.059747549607, 0.577129719002],
        ]
        cases = [
            ("20200", False, -3.579592577784, closed_shell, closed_shell),
            (
                "2u0d0",
                True,
                -3.547663065324,
                [
                    [-1.390153486186, -0.334179849259, -0.195528033827],
                    [-0.334179849259, -0.742150875760, 0.037815040782],
                    [-0.195528033827, 0.037815040782, 0.678805617545],
                ],
                [
                    [-1.351986305377, -0.349546300520, -0.203746749714],
                    [-0.349546300520, -0.754557102533, 0.040610717282],
                    [-0.203746749714, 0.040610717282, 0.656693872486],
                ],
            ),
        ]
        for determinant, unrestricted, scalar, alpha, beta in cases:
            orbitals = ModelOrbitals(
                spin_index_set(n, list(range(n)), list(range(n)), equivalent=not unrestricted),
                spin_index_set(n, [], [], equivalent=not unrestricted),
            )
            container = (
                CanonicalFourCenterHamiltonianContainer(
                    one_body, one_body, two_body, two_body, two_body, orbitals, 0.3, empty, empty
                )
                if unrestricted
                else CanonicalFourCenterHamiltonianContainer(one_body, two_body, orbitals, 0.3, empty)
            )
            reference = Wavefunction(
                StateVectorContainer(np.array([1.0]), [Configuration.from_spin_half_string(determinant)], orbitals)
            )
            h_eff = algorithms.create(_TYPE, "qdk_dsrg_pt2").run(
                reference, Hamiltonian(container), spin_index_set(n, p, p, equivalent=not unrestricted)
            )
            assert h_eff.get_core_energy() == pytest.approx(scalar, abs=1e-10)
            np.testing.assert_allclose(h_eff.get_one_body_integrals()[0], alpha, atol=1e-10)
            np.testing.assert_allclose(h_eff.get_one_body_integrals()[1], beta, atol=1e-10)
