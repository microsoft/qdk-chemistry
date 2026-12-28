"""Tests for the unitary representation containers in QDK/Chemistry."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import copy
import json
import pickle
import tracemalloc
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
from scipy import sparse
from scipy.stats import ortho_group

from qdk_chemistry.algorithms.phase_estimation.circuit_builder.base import (
    IterativeQpeCircuitBuilder,
    QpeCircuitBuilderSettings,
    StandardQpeCircuitBuilder,
)
from qdk_chemistry.algorithms.phase_estimation.circuit_builder.unary_phase_estimation_builder import (
    QdkUnaryQpeCircuitBuilder,
)
from qdk_chemistry.algorithms.phase_estimation.iterative_phase_estimation import IterativePhaseEstimation
from qdk_chemistry.algorithms.phase_estimation.standard_phase_estimation import StandardPhaseEstimation
from qdk_chemistry.algorithms.phase_estimation.unary_phase_estimation import UnaryPhaseEstimation
from qdk_chemistry.data import Circuit, QubitOperator, UnitaryMatrixContainer, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)

from .reference_tolerances import float_comparison_absolute_tolerance, float_comparison_relative_tolerance

_PAULIS = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def _formula_unitary(container: PauliProductFormulaContainer) -> np.ndarray:
    """Multiply out the formula, expanding its repetitions; exp(-i angle P) = cos(angle) I - i sin(angle) P."""

    def product(terms) -> np.ndarray:
        unitary = np.eye(2**container.num_qubits, dtype=complex)
        for term in terms:
            pauli = np.eye(1)
            for qubit in reversed(range(container.num_qubits)):
                pauli = np.kron(pauli, _PAULIS.get(term.pauli_term.get(qubit, "I"), np.eye(2)))
            unitary = (np.cos(term.angle) * np.eye(len(pauli)) - 1j * np.sin(term.angle) * pauli) @ unitary
        return unitary

    repeated = np.linalg.matrix_power(product(container.step_terms), container.step_reps)
    return product(container.suffix_terms) @ repeated @ product(container.prefix_terms)


@pytest.fixture
def step_terms():
    """Create a list of ExponentiatedPauliTerm instances for testing."""
    return [
        ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.5),
        ExponentiatedPauliTerm(pauli_term={1: "Z"}, angle=1.2),
        ExponentiatedPauliTerm(pauli_term={0: "Y", 1: "X"}, angle=0.3),
    ]


@pytest.fixture
def container(step_terms):
    """Create a PauliProductFormulaContainer instance for testing."""
    return PauliProductFormulaContainer(
        step_terms=step_terms,
        step_reps=4,
        num_qubits=2,
    )


class TestExponentiatedPauliTerm:
    """Tests for the ExponentiatedPauliTerm dataclass."""

    def test_attributes(self):
        """Test the attributes of ExponentiatedPauliTerm."""
        term = ExponentiatedPauliTerm(pauli_term={0: "X", 2: "Z"}, angle=1.57)

        assert term.pauli_term == {0: "X", 2: "Z"}
        assert np.isclose(
            term.angle, 1.57, rtol=float_comparison_relative_tolerance, atol=float_comparison_absolute_tolerance
        )

    def test_frozen(self):
        """Test that ExponentiatedPauliTerm is immutable."""
        term = ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.1)
        with pytest.raises(Exception, match="cannot assign to field 'angle'"):
            term.angle = 0.2


class TestPauliProductFormulaContainer:
    """Tests for the PauliProductFormulaContainer class."""

    def test_basic_properties(self, container):
        """Test basic properties of the container."""
        assert container.type == "pauli_product_formula"
        assert container.num_qubits == 2
        assert container.step_reps == 4
        assert len(container.step_terms) == 3

    @pytest.mark.parametrize("scale", [-2.0, 0.5, 2.0])
    def test_energy_period(self, step_terms, scale):
        """Periodic aliases acquire the same phase for either evolution direction."""
        container = PauliProductFormulaContainer(step_terms, step_reps=1, num_qubits=2, scale=scale)
        assert container.energy_period == pytest.approx(2 * np.pi / abs(scale))

    def test_zero_scale_has_no_energy_period(self, step_terms):
        """An identity evolution cannot resolve energy aliases."""
        container = PauliProductFormulaContainer(step_terms, step_reps=1, num_qubits=2, scale=0.0)
        with pytest.raises(ValueError, match="zero evolution-time scale"):
            _ = container.energy_period

    def test_stored_terms_are_read_only(self):
        """Stored term sequences and Pauli maps cannot change after their layout is validated."""
        layer = [ExponentiatedPauliTerm({0: "X"}, 0.5), ExponentiatedPauliTerm({1: "Z"}, 0.25)]
        container = PauliProductFormulaContainer(layer, 1, 2, layer_offsets=(0, 2))

        with pytest.raises(AttributeError, match="append"):
            container.suffix_terms.append(layer[0])  # type: ignore[attr-defined]
        with pytest.raises(TypeError, match="item assignment"):
            container.step_terms[1].pauli_term[0] = "Z"  # type: ignore[index]
        assert container.step_terms[1].pauli_term == {1: "Z"}

    def test_stored_terms_share_one_copy_per_source_map(self):
        """Terms that share a source map share one read-only copy across all segments."""
        x, z = {0: "X"}, {1: "Z"}
        container = PauliProductFormulaContainer(
            [ExponentiatedPauliTerm(x, 0.5), ExponentiatedPauliTerm(z, 0.25), ExponentiatedPauliTerm(x, 0.5)],
            2,
            2,
            prefix_terms=[ExponentiatedPauliTerm(x, 0.25)],
            suffix_terms=[ExponentiatedPauliTerm(z, 0.125)],
        )
        stored = [*container.prefix_terms, *container.step_terms, *container.suffix_terms]
        assert len({id(term.pauli_term) for term in stored}) == 2
        assert [dict(term.pauli_term) for term in stored] == [x, x, z, x, z]

        # Sources freed mid-construction must not alias a later map through a reused id.
        fresh = PauliProductFormulaContainer((ExponentiatedPauliTerm({q: "Y"}, 0.1) for q in range(64)), 1, 64)
        assert [dict(term.pauli_term) for term in fresh.step_terms] == [{q: "Y"} for q in range(64)]

    def test_stored_terms_pickle_and_copy(self, container):
        """Read-only stored terms still pickle and deep-copy."""
        term = container.step_terms[2]

        assert pickle.loads(pickle.dumps(term)) == term
        assert copy.deepcopy(term) == term

    @pytest.mark.parametrize("offsets", [(), (1, 3), (0, 2), (0, 2, 2, 3), (0, 1.0, 3), (False, 3), (0, 3)])
    def test_invalid_layer_offsets(self, step_terms: list[ExponentiatedPauliTerm], offsets: tuple) -> None:
        """Layer boundaries cover the step and contain only disjoint supports."""
        with pytest.raises(ValueError, match="layer_offsets"):
            PauliProductFormulaContainer(step_terms, 1, 2, layer_offsets=offsets)

    def test_empty_layer_offsets(self) -> None:
        """An empty product formula has one boundary and no layers."""
        container = PauliProductFormulaContainer([], 1, 2, layer_offsets=(0,))
        assert container.layer_offsets == (0,)

    def test_layer_offsets_roundtrip(self, tmp_path: Path) -> None:
        """Serialization preserves layers and numeric term ordering beyond ten terms."""
        terms = [ExponentiatedPauliTerm({index % 3: "X"}, 0.01 * index) for index in range(12)]
        container = PauliProductFormulaContainer(terms, 3, 3, scale=0.4, layer_offsets=(0, 3, 6, 9, 12))
        restored_json = PauliProductFormulaContainer.from_json(json.loads(json.dumps(container.to_json())))
        with h5py.File(tmp_path / "layered.h5", "w") as handle:
            container.to_hdf5(handle)
        with h5py.File(tmp_path / "layered.h5", "r") as handle:
            restored_hdf5 = PauliProductFormulaContainer.from_hdf5(handle)
        for restored in (restored_json, restored_hdf5):
            assert restored.step_terms == tuple(terms)
            assert restored.layer_offsets == container.layer_offsets
            assert restored.step_reps == 3
            assert restored.scale == 0.4

    def test_reorder_layer_offsets(self, step_terms: list[ExponentiatedPauliTerm]) -> None:
        """Reordering preserves scale while conservatively splitting declared layers."""
        container = PauliProductFormulaContainer(step_terms, 2, 2, scale=0.4, layer_offsets=(0, 2, 3))
        reordered = container.reorder_terms([1, 2, 0])
        assert reordered.layer_offsets == (0, 1, 2, 3)
        assert reordered.scale == 0.4

    @pytest.mark.parametrize("cancel", [False, True])
    def test_combine_layer_offsets(self, cancel: bool) -> None:
        """Boundary fusion and cancellation retain valid layers on surviving terms."""
        first = PauliProductFormulaContainer(
            [ExponentiatedPauliTerm({0: "X"}, 0.1), ExponentiatedPauliTerm({1: "Z"}, 0.2)],
            1,
            3,
            layer_offsets=(0, 2),
        )
        tail = [ExponentiatedPauliTerm({1: "Z"}, -0.2 if cancel else 0.3)]
        if cancel:
            tail.append(ExponentiatedPauliTerm({0: "X"}, -0.1))
        tail.append(ExponentiatedPauliTerm({2: "Y"}, 0.4))
        combined = first.combine(PauliProductFormulaContainer(tail, 1, 3))
        assert combined.layer_offsets == ((0, 1) if cancel else (0, 2, 3))
        assert len(combined.step_terms) == (1 if cancel else 3)
        assert combined.step_terms[-1] == tail[-1]

    @pytest.mark.parametrize("step_reps", [0, -1])
    def test_non_positive_step_reps_raises(self, step_terms, step_reps):
        """A step repeated zero or fewer times has no defined unitary."""
        with pytest.raises(ValueError, match="step_reps must be a positive integer"):
            PauliProductFormulaContainer(step_terms=step_terms, step_reps=step_reps, num_qubits=2)

    @pytest.mark.parametrize("step_reps", [1.5, 2.0, True, "2", None])
    def test_non_integer_step_reps_raises(self, step_terms, step_reps):
        """A repetition count that is not an integer would only fail later, inside Q#."""
        with pytest.raises(TypeError, match="step_reps must be an integer"):
            PauliProductFormulaContainer(step_terms=step_terms, step_reps=step_reps, num_qubits=2)

    def test_numpy_integer_step_reps_is_normalised(self, step_terms):
        """Integers read back from HDF5 attributes are numpy scalars."""
        container = PauliProductFormulaContainer(step_terms=step_terms, step_reps=np.int64(3), num_qubits=2)

        assert container.step_reps == 3
        assert isinstance(container.step_reps, int)

    @pytest.mark.parametrize("scale", [0.4, 1.0, 2.4])
    def test_update_ordering(self, step_terms, scale):
        """Test setting a new valid evolution ordering."""
        container = PauliProductFormulaContainer(step_terms, step_reps=4, num_qubits=2, scale=scale)
        updated_container = container.reorder_terms([1, 2, 0])

        assert updated_container.step_terms[0] == container.step_terms[1]
        assert updated_container.step_terms[1] == container.step_terms[2]
        assert updated_container.step_terms[2] == container.step_terms[0]
        assert updated_container.scale == scale
        assert updated_container.step_reps == container.step_reps
        assert updated_container.num_qubits == container.num_qubits
        assert updated_container.eigenvalue_from_phase(0.1) == container.eigenvalue_from_phase(0.1)

    def test_update_ordering_invalid(self, container):
        """Test setting an invalid evolution ordering."""
        with pytest.raises(ValueError, match="must match the number of terms"):
            container.reorder_terms([0, 1])

        with pytest.raises(ValueError, match="Invalid permutation"):
            container.reorder_terms([0, 1, 3])

    def test_to_json_roundtrip(self, container):
        """Test JSON serialization and deserialization roundtrip."""
        json_data = container.to_json()
        restored = PauliProductFormulaContainer.from_json(json_data)

        assert restored.type == container.type
        assert restored.num_qubits == container.num_qubits
        assert restored.step_reps == container.step_reps

        for t1, t2 in zip(restored.step_terms, container.step_terms, strict=True):
            assert t1.pauli_term == t2.pauli_term
            assert np.isclose(
                t1.angle, t2.angle, rtol=float_comparison_relative_tolerance, atol=float_comparison_absolute_tolerance
            )

    def test_from_json_pauli_term_keys_are_int(self, container):
        """Regression: JSON keys are strings, but pauli_term keys must be int after deserialization."""
        json_data = container.to_json()
        # Simulate a real JSON roundtrip where all dict keys become strings
        json_string = json.dumps(json_data)
        parsed = json.loads(json_string)

        restored = PauliProductFormulaContainer.from_json(parsed)

        for term in restored.step_terms:
            for key in term.pauli_term:
                assert isinstance(key, int), f"pauli_term key {key!r} should be int, got {type(key).__name__}"

    def test_to_hdf5_roundtrip(self, container, tmp_path):
        """Test HDF5 serialization and deserialization roundtrip."""
        file_path = tmp_path / "ppf_container.h5"

        with h5py.File(file_path, "w") as f:
            grp = f.create_group("container")
            container.to_hdf5(grp)

        with h5py.File(file_path, "r") as f:
            restored = PauliProductFormulaContainer.from_hdf5(f["container"])

        assert restored.type == container.type
        assert restored.num_qubits == container.num_qubits
        assert restored.step_reps == container.step_reps
        assert len(restored.step_terms) == len(container.step_terms)

    @pytest.mark.parametrize("file_format", ["json", "hdf5"])
    @pytest.mark.parametrize("with_endpoints", [False, True])
    def test_serialization_preserves_term_order_and_hash(self, container, file_format, tmp_path, with_endpoints):
        """Restore numeric Pauli keys and order, including double-digit HDF5 term indices."""
        container = PauliProductFormulaContainer(
            [ExponentiatedPauliTerm(container.step_terms[i % 3].pauli_term, i * 0.1) for i in range(13)],
            container.step_reps,
            container.num_qubits,
            container.scale,
            prefix_terms=container.step_terms[:1] if with_endpoints else (),
            suffix_terms=container.step_terms[-1:] if with_endpoints else (),
            group_offsets=tuple(range(14)) if with_endpoints else None,
            layer_offsets=tuple(range(16)) if with_endpoints else None,
        )
        filename = tmp_path / f"formula.pauli_product_formula_container.{file_format}"
        container.to_file(filename, file_format)
        restored = PauliProductFormulaContainer.from_file(filename, file_format)
        assert restored.to_json() == container.to_json()
        assert restored.content_hash() == container.content_hash()
        assert all(isinstance(key, int) for term in restored.step_terms for key in term.pauli_term)

    @pytest.mark.parametrize("fuse", [False, True])
    @pytest.mark.parametrize("step_ratio", [1, 2])
    @pytest.mark.parametrize("time", [-0.25, 0.25])
    def test_combine_phase_inversion(self, fuse, step_ratio, time):
        """All combine paths retain the energy and accumulate signed evolution time."""
        formulas = []
        for step_time, reps in ((time, 2), (time * step_ratio, 3)):
            formula = PauliProductFormulaContainer(
                [
                    ExponentiatedPauliTerm({0: "Z"}, 0.1 * step_time),
                    ExponentiatedPauliTerm({}, 0.1 * step_time),
                    ExponentiatedPauliTerm({0: "Z"}, 0.1 * step_time),
                ],
                reps,
                1,
                scale=step_time * reps,
            )
            formulas.append(formula.fuse_boundaries() if fuse else formula)

        combined = formulas[0].combine(formulas[1])
        total_time = time * (2 + 3 * step_ratio)
        unitary = _formula_unitary(combined)
        np.testing.assert_allclose(unitary, _formula_unitary(formulas[1]) @ _formula_unitary(formulas[0]), atol=1e-14)
        phase = (np.angle(unitary[0, 0]) / (2 * np.pi)) % 1.0
        assert combined.scale == pytest.approx(total_time)
        assert combined.eigenvalue_from_phase(phase) == pytest.approx(0.3)
        assert combined.energy_period == pytest.approx(2 * np.pi / abs(total_time))

    @pytest.mark.parametrize(
        ("first_scale", "second_scale"),
        [(np.nan, 1.0), (1.0, np.nan), (np.inf, 1.0), (1.0, -np.inf), (1e308, 1e308)],
    )
    def test_combine_rejects_nonfinite_scale(self, first_scale, second_scale):
        """Reject nonfinite operand scales and overflow of their sum."""
        terms = [ExponentiatedPauliTerm({0: "Z"}, 0.1)]
        first = PauliProductFormulaContainer(terms, 1, 1, scale=first_scale)
        second = PauliProductFormulaContainer(terms, 1, 1, scale=second_scale)
        with pytest.raises(ValueError, match="nonfinite"):
            first.combine(second)

    def test_combine_no_adjacent_identical(self):
        """Test combine when no adjacent terms share the same Pauli string."""
        a = PauliProductFormulaContainer(
            step_terms=[
                ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.1),
                ExponentiatedPauliTerm(pauli_term={1: "Z"}, angle=0.2),
            ],
            step_reps=2,
            num_qubits=2,
        )
        b = PauliProductFormulaContainer(
            step_terms=[
                ExponentiatedPauliTerm(pauli_term={0: "Y"}, angle=0.3),
                ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.4),
            ],
            step_reps=2,
            num_qubits=2,
        )
        result = a.combine(b)

        # a expanded: [X, Z, X, Z], b expanded: [Y, X, Y, X]
        # No adjacent duplicates anywhere, so all 8 terms survive.
        assert result.step_reps == 1
        assert len(result.step_terms) == 8
        expected_angles = [0.1, 0.2, 0.1, 0.2, 0.3, 0.4, 0.3, 0.4]
        for term, expected in zip(result.step_terms, expected_angles, strict=True):
            assert np.isclose(term.angle, expected, atol=1e-14)

    def test_combine_with_adjacent_identical(self):
        """Test combine where adjacent identical Pauli terms get merged."""
        a = PauliProductFormulaContainer(
            step_terms=[
                ExponentiatedPauliTerm(pauli_term={0: "Y"}, angle=1.5),
                ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.5),
            ],
            step_reps=2,
            num_qubits=1,
        )
        b = PauliProductFormulaContainer(
            step_terms=[
                ExponentiatedPauliTerm(pauli_term={0: "X"}, angle=0.7),
                ExponentiatedPauliTerm(pauli_term={0: "Z"}, angle=1.5),
            ],
            step_reps=1,
            num_qubits=1,
        )
        result = a.combine(b)

        # a expanded: [Y(1.5), X(0.5), Y(1.5), X(0.5)], b expanded: [X(0.7), Z(1.5)]
        # Only the two adjacent X terms at the boundary are merged into X(1.2)
        assert result.step_reps == 1
        assert len(result.step_terms) == 5

        assert result.step_terms[0].pauli_term == {0: "Y"}
        assert np.isclose(result.step_terms[0].angle, 1.5, atol=1e-14)
        assert result.step_terms[1].pauli_term == {0: "X"}
        assert np.isclose(result.step_terms[1].angle, 0.5, atol=1e-14)
        assert result.step_terms[2].pauli_term == {0: "Y"}
        assert np.isclose(result.step_terms[2].angle, 1.5, atol=1e-14)
        assert result.step_terms[3].pauli_term == {0: "X"}
        assert np.isclose(result.step_terms[3].angle, 1.2, atol=1e-14)
        assert result.step_terms[4].pauli_term == {0: "Z"}
        assert np.isclose(result.step_terms[4].angle, 1.5, atol=1e-14)

    def test_summary(self, container):
        """Test the summary generation of the container."""
        summary = container.get_summary()

        assert "Pauli Product Formula Container" in summary
        assert "Number of qubits: 2" in summary
        assert "Number of step terms: 3" in summary
        assert "Step repetitions: 4" in summary

    def test_legacy_hash_and_reordering_scale_are_unchanged(self):
        """Ordinary formulas keep their baseline hash and scale when reordered."""
        original = PauliProductFormulaContainer([ExponentiatedPauliTerm({0: "X"}, 0.5)], 4, 2, scale=1.7)
        assert original.content_hash() == "c2b1c5b0979d3d48"  # da61805e2 baseline
        assert original.reorder_terms([0]).content_hash() == original.content_hash()

    @pytest.mark.parametrize("inverse_reps", [1, 4])
    def test_combine_with_inverse_cancels(self, container, inverse_reps):
        """Fuse a formula with its inverse, including complete cancellation."""
        inverse = PauliProductFormulaContainer(
            [ExponentiatedPauliTerm(term.pauli_term, -term.angle) for term in reversed(container.step_terms)],
            inverse_reps,
            2,
            scale=container.scale,
        )
        result = container.combine(inverse)
        assert result.step_reps == 1
        assert result.scale == container.scale + inverse.scale
        assert result.step_terms == container.step_terms * (4 - inverse_reps)

    @pytest.mark.parametrize("repetitions", [3, 10**9])
    @pytest.mark.parametrize("cancel", [False, True])
    def test_group_boundary_fusion_stays_compact(self, cancel: bool, repetitions: int) -> None:
        """Fuse reordered commuting boundaries without storing each repetition or changing the evolution."""
        left = [ExponentiatedPauliTerm({0: "X"}, 0.125), ExponentiatedPauliTerm({1: "X"}, 0.25)]
        middle = [ExponentiatedPauliTerm({0: "Z"}, 0.3)]
        right = [ExponentiatedPauliTerm(t.pauli_term, -t.angle if cancel else t.angle) for t in reversed(left)]
        formula = PauliProductFormulaContainer(
            left + middle + right, repetitions, 2, group_offsets=(0, 2, 3, 5), layer_offsets=(0, 2, 3, 5)
        )
        fused = formula.fuse_boundaries(atol=0.0)
        assert fused.num_pauli_exponentials == 5 * repetitions - (4 if cancel else 2) * (repetitions - 1)
        assert fused.num_stored_terms <= 8
        assert fused.prefix_terms == tuple(left)
        assert fused.suffix_terms == tuple(middle + right)
        assert fused.combine(fused, atol=0.0).num_stored_terms <= 8
        if repetitions < 10**9:  # Only small repetition counts can be multiplied out.
            fused_unitary = _formula_unitary(fused)
            np.testing.assert_allclose(
                fused_unitary, _formula_unitary(formula), atol=float_comparison_absolute_tolerance
            )
            np.testing.assert_allclose(
                _formula_unitary(fused.combine(fused, atol=0.0)),
                fused_unitary @ fused_unitary,
                atol=float_comparison_absolute_tolerance,
            )

    def test_combine_different_bodies_includes_endpoints(self) -> None:
        """The general flatten-and-merge fallback preserves both formulas' endpoints."""
        x, y, z = [ExponentiatedPauliTerm({0: axis}, 0.125) for axis in "XYZ"]
        phase = ExponentiatedPauliTerm({}, 0.125)
        inverse_y = ExponentiatedPauliTerm(y.pauli_term, -y.angle)
        first = PauliProductFormulaContainer(
            [x, z], 2, 1, prefix_terms=[phase], suffix_terms=[y], layer_offsets=(0, 1, 2, 3, 4)
        )
        second = PauliProductFormulaContainer(
            [x], 3, 1, prefix_terms=[inverse_y], suffix_terms=[phase], layer_offsets=(0, 1, 2, 3)
        )
        combined = first.combine(second)
        assert combined.step_reps == 1
        assert combined.prefix_terms == combined.suffix_terms == ()
        assert combined.step_terms == (phase, x, z, x, z, ExponentiatedPauliTerm(x.pauli_term, 0.375), phase)


def _block_sparse(seed: int) -> sparse.csc_array:
    """Return a row-permuted 8x8 block-diagonal orthogonal matrix."""
    blocks = [sparse.coo_array(ortho_group.rvs(2, random_state=seed)), ortho_group.rvs(4, random_state=seed + 1)]
    matrix = sparse.block_diag([*blocks, [[1.0]], [[-1.0]]], format="csc")[np.random.default_rng(seed).permutation(8)]
    return sparse.csc_array(matrix)


class TestUnitaryMatrixContainer:
    """Tests for UnitaryMatrixContainer."""

    @pytest.mark.parametrize(("rows", "cols"), [(2, 1), (2, 2), (4, 3), (8, 8)])
    def test_dense_isometry(self, rows, cols):
        """Orthonormal columns, to within rounding, are copied in and stored read-only as float64."""
        matrix = ortho_group.rvs(rows, random_state=rows + cols)[:, :cols]
        expected = matrix.copy()
        container = UnitaryMatrixContainer(matrix)
        matrix[0, 0] = 5.0

        assert (container.type, container.num_qubits, container.num_columns) == (
            "unitary_matrix",
            rows.bit_length() - 1,
            cols,
        )
        assert container.is_square == (rows == cols)
        assert not container.is_sparse
        assert container.matrix.dtype == np.float64
        assert not container.matrix.flags.writeable
        np.testing.assert_array_equal(container.to_dense(), expected)
        UnitaryMatrixContainer(expected + 1e-12)
        assert UnitaryMatrixContainer(np.eye(4, dtype=int)[[2, 0, 3, 1]]).matrix.dtype == np.float64

    @pytest.mark.parametrize("stored_sparse", [False, True], ids=["dense", "sparse"])
    def test_matrix_is_returned_by_copy(self, stored_sparse):
        """Mutating the returned matrix leaves the container, its hash and its JSON unchanged."""
        expected = _block_sparse(4).toarray()
        container = UnitaryMatrixContainer(sparse.csc_array(expected) if stored_sparse else expected)
        content_hash, serialized = container.content_hash(), container.to_json()
        returned = container.matrix
        if stored_sparse:
            returned.data[:] = 0.0
            returned.indices[:] = 0
        else:
            assert not returned.flags.writeable
            returned.setflags(write=True)
            returned[:] = 0.0

        np.testing.assert_array_equal(container.to_dense(), expected)
        assert container.content_hash() == content_hash
        assert container.to_json() == serialized

    @pytest.mark.parametrize("kind", ["csc_array", "csr_matrix", "coo_array"])
    def test_sparse_is_canonical_csc(self, kind):
        """Any SciPy sparse input is stored as a canonical CSC array without explicit zeros."""
        dense = _block_sparse(3).toarray()
        container = UnitaryMatrixContainer(getattr(sparse, kind)(dense))

        assert container.is_sparse
        assert isinstance(container.matrix, sparse.csc_array)
        assert container.matrix.has_canonical_format
        assert container.matrix.nnz == np.count_nonzero(dense)
        np.testing.assert_array_equal(container.to_dense(), dense)

    def test_wide_sparse_stays_sparse(self):
        """Validating and combining a 12-qubit signed permutation never forms a dense 4096x4096 array."""
        dimension = 1 << 12
        permutation = np.random.default_rng(0).permutation(dimension)
        signs = np.where(permutation % 2 == 0, 1.0, -1.0)
        matrix = sparse.csc_array((signs, permutation, np.arange(dimension + 1)), shape=(dimension, dimension))
        column = np.random.default_rng(1).normal(size=(dimension, 1))
        column /= np.linalg.norm(column)
        tracemalloc.start()
        try:
            combined = UnitaryMatrixContainer(column).combine(UnitaryMatrixContainer(matrix))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        np.testing.assert_array_equal(combined.to_dense(), matrix @ column)
        # A dense 4096x4096 float64 array alone takes 128 MiB.
        assert peak < 8 * 1024 * 1024, f"peak was {peak / 2**20:.1f} MiB"

    def test_sparse_validation_bounds_gram_storage(self):
        """A shared row would make every entry of the Gram matrix nonzero."""
        size = 1024
        matrix = sparse.csc_array((np.ones(size), np.zeros(size, dtype=int), np.arange(size + 1)), shape=(size, size))
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="orthonormal"):
                UnitaryMatrixContainer(matrix)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 8 * 1024 * 1024, f"peak was {peak / 2**20:.1f} MiB"

        # The first and last columns must be compared even though they fall in different batches.
        matrix = sparse.identity(size, format="csc")
        matrix.indices[-1] = 0
        with pytest.raises(ValueError, match="orthonormal"):
            UnitaryMatrixContainer(matrix)

    @pytest.mark.parametrize("stored_sparse", [False, True], ids=["dense", "sparse"])
    def test_complex(self, stored_sparse):
        """Complex input is stored as float64 when its imaginary part is round-off and rejected otherwise."""
        real = _block_sparse(6) if stored_sparse else ortho_group.rvs(8, random_state=6)
        for imaginary in (0.0, 1e-15, 1e-12):
            noisy = real.astype(np.complex128)
            (noisy.data if stored_sparse else noisy)[:] += 1j * imaginary
            if imaginary > 1e-13:
                with pytest.raises(ValueError, match="real matrix"):
                    UnitaryMatrixContainer(noisy)
                continue
            container = UnitaryMatrixContainer(noisy)
            assert container.matrix.dtype == np.float64
            assert container.content_hash() == UnitaryMatrixContainer(real).content_hash()

    @pytest.mark.parametrize(
        ("matrix", "error", "match"),
        [
            (np.array([["a", "b"], ["c", "d"]]), TypeError, "numeric"),
            (np.array([[None, 1], [1, None]]), TypeError, "numeric"),
            (np.ones(4) / 2, ValueError, "two-dimensional"),
            (np.eye(3), ValueError, "power-of-two row count"),
            (np.eye(1), ValueError, "power-of-two row count"),
            (np.zeros((4, 0)), ValueError, "between 1 and 4 columns"),
            (np.vstack([np.eye(2), np.zeros((2, 2))]).T, ValueError, "between 1 and 2 columns"),
            (np.full((2, 2), np.nan), ValueError, "finite"),
            (np.array([[1.0, 1.0], [0.0, 1.0]]), ValueError, "orthonormal"),
            (2.0 * np.eye(2), ValueError, "orthonormal"),
            (sparse.csc_array(np.diag([1.0, 0.5])), ValueError, "orthonormal"),
            (sparse.csc_array(np.array([[1.0, 1.0], [0.0, 1.0]]) / [1.0, np.sqrt(2.0)]), ValueError, "orthonormal"),
            (np.diag([1.0, 1j]), ValueError, "real matrix"),
            (sparse.csc_array(np.diag([1.0, 1j])), ValueError, "real matrix"),
        ],
    )
    def test_rejects_invalid(self, matrix, error, match):
        """Non-numeric input raises TypeError, and invalid shapes, entries or columns raise ValueError."""
        with pytest.raises(error, match=match):
            UnitaryMatrixContainer(matrix)

    @pytest.fixture(params=["dense", "sparse", "dense-isometry", "sparse-isometry"])
    def matrix_container(self, request):
        """A container of each storage format, square and isometric."""
        matrix = _block_sparse(5)
        if "-" in request.param:
            matrix = sparse.csc_array(matrix[:, :3])
        return UnitaryMatrixContainer(matrix if request.param.startswith("sparse") else matrix.toarray())

    def test_roundtrip(self, matrix_container, tmp_path):
        """JSON, HDF5 and file round trips, directly and through UnitaryRepresentation, preserve the matrix exactly."""
        data = json.loads(json.dumps(matrix_container.to_json()))
        assert data["container_type"] == "unitary_matrix"
        restored = [UnitaryMatrixContainer.from_json(data), UnitaryRepresentation.from_json(data).get_container()]
        with h5py.File(tmp_path / "unitary.h5", "w") as file:
            UnitaryRepresentation(matrix_container).to_hdf5(file.create_group("unitary"))
        with h5py.File(tmp_path / "unitary.h5", "r") as file:
            restored.append(UnitaryMatrixContainer.from_hdf5(file["unitary"]))
            restored.append(UnitaryRepresentation.from_hdf5(file["unitary"]).get_container())
        for file_format in ("json", "hdf5"):
            path = tmp_path / f"matrix.unitary_matrix_container.{file_format}"
            matrix_container.to_file(path, file_format)
            restored.append(UnitaryMatrixContainer.from_file(path, file_format))

        for result in restored:
            assert isinstance(result, UnitaryMatrixContainer)
            assert result.is_sparse == matrix_container.is_sparse
            assert result.matrix.dtype == matrix_container.matrix.dtype
            np.testing.assert_array_equal(result.to_dense(), matrix_container.to_dense())
            assert result.content_hash() == matrix_container.content_hash()

    def test_unknown_format_raises(self):
        """An unknown storage format in the serialized data is rejected."""
        data = UnitaryMatrixContainer(np.eye(2)).to_json()
        data["format"] = "banded"
        with pytest.raises(ValueError, match="storage format"):
            UnitaryMatrixContainer.from_json(data)

    def test_content_hash(self):
        """Equal inputs hash equally, and storage changes the hash."""
        matrix = _block_sparse(9)
        assert UnitaryMatrixContainer(matrix).content_hash() == UnitaryMatrixContainer(matrix.copy()).content_hash()
        assert UnitaryMatrixContainer(matrix).content_hash() != UnitaryMatrixContainer(matrix.toarray()).content_hash()

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (ortho_group.rvs(4, random_state=1)[:, :2], ortho_group.rvs(4, random_state=2)),
            (_block_sparse(1), _block_sparse(2)),
            (_block_sparse(3), ortho_group.rvs(8, random_state=4)),
            (ortho_group.rvs(8, random_state=4), _block_sparse(3)),
        ],
        ids=["dense", "sparse", "sparse-then-dense", "dense-then-sparse"],
    )
    def test_combine(self, first, second):
        """``a.combine(b)`` is ``b @ a``, sparse only when both are sparse."""
        combined = UnitaryMatrixContainer(first).combine(UnitaryMatrixContainer(second))
        assert combined.is_sparse == (sparse.issparse(first) and sparse.issparse(second))
        expected = sparse.csc_array(second) @ sparse.csc_array(first)
        np.testing.assert_allclose(combined.to_dense(), expected.toarray(), atol=1e-14)

    @pytest.mark.parametrize("store", [np.asarray, sparse.csc_array], ids=["dense", "sparse"])
    def test_combine_with_roundoff(self, store):
        """Composition uses the orthonormal factors, without changing the stored inputs."""
        angle = np.deg2rad(16)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]], dtype=np.float32)
        step = UnitaryMatrixContainer(store(rotation))
        combined = step.combine(step).combine(step)
        unit = rotation.astype(float) / np.linalg.norm(rotation[:, 0].astype(float))
        np.testing.assert_allclose(combined.to_dense(), unit @ unit @ unit, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(step.to_dense(), rotation)
        assert combined.is_sparse == step.is_sparse

        # The polar factor of a symmetric positive definite matrix is the identity.
        column = UnitaryMatrixContainer(store([[1.0], [0.0]]))
        near_identity = UnitaryMatrixContainer(store([[1.0, 6e-9], [6e-9, 1.0]]))
        np.testing.assert_allclose(column.combine(near_identity).to_dense(), column.to_dense(), atol=1e-14)

    def test_combine_rejects_mismatch(self):
        """Different widths, a non-square second factor or another container type are rejected."""
        container = UnitaryMatrixContainer(np.eye(4))
        with pytest.raises(ValueError, match="2 and 1 qubits"):
            container.combine(UnitaryMatrixContainer(np.eye(2)))
        with pytest.raises(ValueError, match="square"):
            container.combine(UnitaryMatrixContainer(np.eye(4)[:, :2]))
        other = PauliProductFormulaContainer([ExponentiatedPauliTerm({0: "X"}, 0.1)], 1, 2)
        with pytest.raises(TypeError, match="PauliProductFormulaContainer"):
            container.combine(other)

    def test_summary_and_representation(self):
        """The summary names the kind, width, shape and storage, and the representation reports the width."""
        assert UnitaryMatrixContainer(np.eye(4)).get_summary() == "Real orthogonal matrix (2 qubits, 4x4, dense)"
        summary = UnitaryRepresentation(UnitaryMatrixContainer(_block_sparse(4)[:, :3])).get_summary()
        assert summary.startswith("Real isometry (3 qubits, 8x3, sparse, ")

        representation = UnitaryRepresentation(UnitaryMatrixContainer(np.eye(8)[:, :3]))
        assert representation.get_container_type() == "unitary_matrix"
        assert representation.get_num_qubits() == representation.get_num_system_qubits() == 3
        with pytest.raises(NotImplementedError):
            representation.get_container().eigenvalue_from_phase(0.25)

    @pytest.mark.parametrize(
        ("estimator_type", "builder_type"),
        [
            (StandardPhaseEstimation, StandardQpeCircuitBuilder),
            (IterativePhaseEstimation, IterativeQpeCircuitBuilder),
            (UnaryPhaseEstimation, QdkUnaryQpeCircuitBuilder),
        ],
    )
    def test_phase_estimation_rejects_matrix_before_running(self, monkeypatch, estimator_type, builder_type):
        """Phase estimation rejects a matrix container before building or executing any circuit."""
        builder = Mock(spec=builder_type)
        builder.settings.return_value = QpeCircuitBuilderSettings()
        builder._create_nested.return_value.run.return_value = UnitaryRepresentation(UnitaryMatrixContainer(np.eye(2)))
        executor = Mock()
        executor.name.return_value = "qdk_sparse_state_simulator"
        estimator = estimator_type()
        nested = {"qpe_circuit_builder": builder, "circuit_executor": executor}
        monkeypatch.setattr(estimator, "_create_nested", nested.__getitem__)
        with pytest.raises(TypeError, match="phases map to eigenvalues; got unitary_matrix"):
            estimator.run(state_preparation=Mock(spec=Circuit), qubit_hamiltonian=QubitOperator(["Z"], [1.0]))
        builder.run.assert_not_called()
        executor.run.assert_not_called()
