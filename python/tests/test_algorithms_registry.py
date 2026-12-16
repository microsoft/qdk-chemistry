"""Tests for algorithms registry functionality."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import gc
import weakref
from unittest.mock import MagicMock

import numpy as np
import pytest

from qdk_chemistry._core._algorithms import ScfSolverFactory
from qdk_chemistry.algorithms import (
    EffectiveHamiltonianConstructor,
    QdkDuccConstructor,
    ReplicaStabilizerRenyiEntropy,
    ScfSolver,
    registry,
)
from qdk_chemistry.data import AlgorithmRef, Settings, Structure
from qdk_chemistry.plugins import DuplicateRegistrationError
from qdk_chemistry.plugins.qiskit import (
    QDK_CHEMISTRY_HAS_QISKIT,
    QDK_CHEMISTRY_HAS_QISKIT_AER,
    QDK_CHEMISTRY_HAS_QISKIT_NATURE,
)
from qdk_chemistry.remote.job import Job
from tests.helpers import create_dense_wavefunction

try:
    import pyscf  # noqa: F401

    PYSCF_AVAILABLE = True
except ImportError:
    PYSCF_AVAILABLE = False


def test_stabilizer_renyi_entropy_registration():
    """Expose the replica backend and its default settings through the registry."""
    assert registry.available("stabilizer_renyi_entropy") == ["replica"]
    assert registry.show_default("stabilizer_renyi_entropy") == "replica"
    algorithm = registry.create("stabilizer_renyi_entropy")
    assert algorithm.type_name() == "stabilizer_renyi_entropy"
    assert algorithm.name() == "replica"
    assert algorithm.settings().get("normalization_tolerance") == 1e-12
    assert algorithm.settings().get("numerical_tolerance") == 1e-12
    configured = registry.create("stabilizer_renyi_entropy", normalization_tolerance=1e-10, numerical_tolerance=1e-9)
    assert configured.settings().get("normalization_tolerance") == 1e-10
    assert configured.settings().get("numerical_tolerance") == 1e-9


def test_stabilizer_renyi_entropy_cache(tmp_path, monkeypatch):
    """Load an entropy result from cache without rerunning the calculation."""
    wavefunction = create_dense_wavefunction([0.6, -0.8])
    algorithm = registry.create("stabilizer_renyi_entropy")
    result = algorithm.run(wavefunction, cache=tmp_path)
    implementation = MagicMock(side_effect=AssertionError("A cache hit must not rerun the replica calculation."))
    monkeypatch.setattr(ReplicaStabilizerRenyiEntropy, "_run_impl", implementation)
    cached = registry.create("stabilizer_renyi_entropy").run(wavefunction, cache=tmp_path)
    implementation.assert_not_called()
    assert type(result) is type(cached) is float
    assert cached == result


def test_algorithm_wrapper_forwards_remote_execution_options(monkeypatch):
    """Remote execution options are handled outside the wrapped algorithm."""
    algorithm = object()
    backend = object()
    remote_run = MagicMock(return_value="remote result")
    monkeypatch.setattr("qdk_chemistry.remote.proxy.run", remote_run)

    wrapped = registry._AlgorithmWrapper(algorithm)
    result = wrapped.run(
        "input",
        keyword="value",
        cache="cache",
        remote=backend,
        force_rerun=True,
    )

    assert result == "remote result"
    remote_run.assert_called_once_with(
        algorithm,
        "input",
        keyword="value",
        cache="cache",
        remote=backend,
        force_rerun=True,
    )


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(None, id="none"),
        pytest.param((42,), id="singleton-tuple"),
        pytest.param((), id="empty-tuple"),
    ],
)
def test_algorithm_wrapper_local_cache_satisfies_remote_run(tmp_path, result):
    """A complete local result is a cache hit when a remote is later requested."""

    class CachedAlgorithm:
        calls = 0

        def hash(self):
            return "cached_result"

        def run(self):
            self.calls += 1
            return result

        def type_name(self):
            return "test_algorithm"

        def name(self):
            return "cached_result"

        def settings(self):
            settings = MagicMock()
            settings.to_dict.return_value = {}
            return settings

    implementation = CachedAlgorithm()
    algorithm = registry._AlgorithmWrapper(implementation)
    backend = MagicMock()
    backend.submit.side_effect = AssertionError("remote backend was submitted")

    assert algorithm.run(cache=tmp_path) == result
    assert algorithm.run(cache=tmp_path, remote=backend) == result
    assert implementation.calls == 1
    backend.submit.assert_not_called()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(None, id="none"),
        pytest.param((42,), id="singleton-tuple"),
        pytest.param((), id="empty-tuple"),
    ],
)
def test_algorithm_wrapper_remote_cache_satisfies_local_run(tmp_path, result):
    """A remotely fetched result is a cache hit for a later local request."""
    implementation = MagicMock()
    implementation.hash.return_value = "cached_result"
    implementation.type_name.return_value = "test_algorithm"
    implementation.name.return_value = "cached_result"
    implementation.settings().to_dict.return_value = {}
    algorithm = registry._AlgorithmWrapper(implementation)
    backend = MagicMock()
    job = Job(
        job_id="remote-job",
        backend="test",
        backend_config={},
        backend_state={},
        status="succeeded",
    )
    job.fetch = MagicMock(return_value=result)
    job.attach_backend(backend)
    backend.submit.return_value = job

    assert algorithm.run(cache=tmp_path, remote=backend) == result
    assert algorithm.run(cache=tmp_path) == result
    implementation.run.assert_not_called()
    backend.submit.assert_called_once()


def test_algorithm_wrapper_does_not_reserve_poll_interval():
    """An algorithm can define its own poll_interval keyword argument."""
    algorithm = MagicMock()
    wrapped = registry._AlgorithmWrapper(algorithm)

    wrapped.run("input", poll_interval=0.25)

    algorithm.run.assert_called_once_with("input", poll_interval=0.25)


def test_native_factory_preserves_python_algorithm_and_settings():
    """C++ ownership must retain Python overrides and Settings subclasses."""

    class CustomSettings(Settings):
        marker = "python settings"

        def __init__(self):
            super().__init__()
            self._set_default("energy", "double", 1.25)

    class CustomSolver(ScfSolver):
        def __init__(self):
            super().__init__()
            self._settings = CustomSettings()
            self.marker = "python algorithm"

        def name(self):
            return "binding_lifetime_test"

        def _run_impl(self, structure, charge, spin_multiplicity, basis_or_guess):  # noqa: ARG002
            assert self.marker == "python algorithm"
            assert self.settings().marker == "python settings"
            return self.settings().get("energy"), None

    ScfSolverFactory.register_instance(CustomSolver)
    try:
        solver = ScfSolverFactory.create("binding_lifetime_test")
        settings_ref = weakref.ref(solver.settings())
        gc.collect()
        assert isinstance(solver, CustomSolver)
        settings = settings_ref()
        assert isinstance(settings, CustomSettings)
        settings.set("energy", 2.5)
        structure = Structure(np.zeros((1, 3)), ["H"])
        assert solver.run(structure, 0, 2, "sto-3g") == (2.5, None)

        # This path creates and destroys the Python solver entirely from C++.
        ref = AlgorithmRef("scf_solver", "binding_lifetime_test")
        gc.collect()
        assert ref.settings.get("energy") == 1.25
    finally:
        ScfSolverFactory.unregister_instance("binding_lifetime_test")


class TestRegistryShowDefault:
    """Test the show_default function in the registry module."""

    def test_show_default_returns_dict_when_no_type_specified(self):
        """Test that show_default returns a dict when called without arguments."""
        defaults = registry.show_default()

        # Should return a dictionary
        assert isinstance(defaults, dict)

        # Should have entries for all known algorithm types
        expected_types = [
            "active_space_selector",
            "dynamical_correlation_calculator",
            "effective_hamiltonian_constructor",
            "geometry_optimizer",
            "hamiltonian_constructor",
            "orbital_localizer",
            "multi_configuration_calculator",
            "multi_configuration_scf",
            "projected_multi_configuration_calculator",
            "scf_solver",
            "stability_checker",
            "stabilizer_renyi_entropy",
            "expectation_estimator",
            "state_prep",
            "qubit_mapper",
            "circuit_executor",
            "controlled_circuit_mapper",
            "phase_estimation",
            "hamiltonian_unitary_builder",
            "circuit_executor",
        ]

        for algorithm_type in expected_types:
            assert algorithm_type in defaults, f"Expected algorithm type '{algorithm_type}' not found in defaults"
            assert isinstance(defaults[algorithm_type], str), f"Default for '{algorithm_type}' should be a string"
            assert len(defaults[algorithm_type]) > 0, f"Default for '{algorithm_type}' should not be empty"

    def test_show_default_returns_string_for_specific_type(self):
        """Test that show_default returns a string when called with a specific type."""
        # Test for active space selector
        default_active_space_selector = registry.show_default("active_space_selector")
        assert isinstance(default_active_space_selector, str)
        assert default_active_space_selector == "qdk_autocas_eos"

        # Test for hamiltonian constructor
        default_hamiltonian_constructor = registry.show_default("hamiltonian_constructor")
        assert isinstance(default_hamiltonian_constructor, str)
        assert default_hamiltonian_constructor == "qdk"

        # Test for effective Hamiltonian constructor
        default_effective_hamiltonian_constructor = registry.show_default("effective_hamiltonian_constructor")
        assert isinstance(default_effective_hamiltonian_constructor, str)
        assert default_effective_hamiltonian_constructor == "qdk_ducc"

        # Test for multi configuration SCF
        if PYSCF_AVAILABLE:
            default_mcscf = registry.show_default("multi_configuration_scf")
            assert isinstance(default_mcscf, str)
            assert default_mcscf == "pyscf"

        # Test for qubit mapper
        default_qubit_mapper = registry.show_default("qubit_mapper")
        assert isinstance(default_qubit_mapper, str)
        assert default_qubit_mapper == "qdk"

        # Test for SCF solver
        default_scf = registry.show_default("scf_solver")
        assert isinstance(default_scf, str)
        assert default_scf == "qdk"

        # Test for circuit executor
        default_circuit_executor = registry.show_default("circuit_executor")
        assert isinstance(default_circuit_executor, str)
        assert default_circuit_executor == "qdk_sparse_state_simulator"

        # Test for expectation estimator
        default_expectation_estimator = registry.show_default("expectation_estimator")
        assert isinstance(default_expectation_estimator, str)
        assert default_expectation_estimator == "qdk"

        # Test for phase estimation
        default_phase_estimation = registry.show_default("phase_estimation")
        assert isinstance(default_phase_estimation, str)
        assert default_phase_estimation == "qdk_iterative"

        # Test for time evolution builder
        default_unitary_builder = registry.show_default("hamiltonian_unitary_builder")
        assert isinstance(default_unitary_builder, str)
        assert default_unitary_builder == "trotter"

        # Test for controlled evolution circuit mapper
        default_controlled_circuit_mapper = registry.show_default("controlled_circuit_mapper")
        assert isinstance(default_controlled_circuit_mapper, str)
        assert default_controlled_circuit_mapper == "pauli_sequence"

    def test_show_default_returns_empty_string_for_unknown_type(self):
        """Test that show_default returns empty string for unknown algorithm type."""
        result = registry.show_default("nonexistent_type")
        assert result == ""

    def test_show_default_consistent_with_available(self):
        """Test that default algorithms are actually available in the registry."""
        defaults = registry.show_default()
        available = registry.available()

        for algorithm_type, default_name in defaults.items():
            # Each default should be in the available list for that type
            assert algorithm_type in available, f"Algorithm type '{algorithm_type}' not in available algorithms"
            if algorithm_type == "geometry_optimizer" and not available[algorithm_type]:
                continue  # geomeTRIC-backed optimizer is optional
            if default_name == "pyscf" and not PYSCF_AVAILABLE:
                continue  # Skip check if pyscf is not available
            assert default_name in available[algorithm_type], (
                f"Default algorithm '{default_name}' for type '{algorithm_type}' "
                f"not found in available algorithms: {available[algorithm_type]}"
            )

    def test_default_algorithm_can_be_created(self):
        """Test that default algorithms can actually be instantiated."""
        defaults = registry.show_default()

        for algorithm_type, default_name in defaults.items():
            if algorithm_type == "geometry_optimizer" and default_name not in registry.available(algorithm_type):
                continue  # geomeTRIC-backed optimizer is optional
            if default_name == "pyscf" and not PYSCF_AVAILABLE:
                continue  # Skip check if pyscf is not available
            # Should be able to create the default algorithm
            algorithm = registry.create(algorithm_type, default_name)
            assert algorithm is not None
            assert algorithm.type_name() == algorithm_type


class TestRegistryCreate:
    """Test the create function in the registry module."""

    def test_create_ducc_constructor(self):
        """DUCC is exported directly and available through the default factory."""
        constructor = QdkDuccConstructor()
        assert isinstance(constructor, EffectiveHamiltonianConstructor)
        assert constructor.name() == "qdk_ducc"
        assert constructor.settings().get("level") == 2
        default = registry.create("effective_hamiltonian_constructor")
        assert default.name() == "qdk_ducc"
        assert default.settings().get("level") == 2
        for level in range(3):
            configured = registry.create("effective_hamiltonian_constructor", "qdk_ducc", level=level)
            assert configured.settings().get("level") == level

    def test_create_default_algorithm(self):
        """Test creating the default algorithm without specifying name."""
        # Create using None for algorithm_name
        scf = registry.create("scf_solver", None)
        assert scf is not None
        assert scf.type_name() == "scf_solver"

        # Create using empty string
        scf2 = registry.create("scf_solver", "")
        assert scf2 is not None
        assert scf2.type_name() == "scf_solver"

    def test_create_named_algorithm(self):
        """Test creating a specific algorithm by name."""
        # Create a QDK SCF solver
        scf = registry.create("scf_solver", "qdk")
        assert scf is not None
        assert scf.name() == "qdk"
        assert scf.type_name() == "scf_solver"

    def test_create_with_kwargs(self):
        """Test creating an algorithm with settings passed as kwargs."""
        # Create an SCF solver with custom settings
        scf = registry.create("scf_solver", "qdk", max_iterations=100)
        assert scf is not None
        settings = scf.settings().to_dict()
        assert settings["max_iterations"] == 100

    def test_create_with_multiple_kwargs(self):
        """Test creating an algorithm with multiple settings."""
        scf = registry.create(
            "scf_solver",
            "qdk",
            max_iterations=75,
            convergence_threshold=1e-8,
        )
        assert scf is not None
        settings = scf.settings().to_dict()
        assert settings["max_iterations"] == 75
        assert settings["convergence_threshold"] == 1e-8

    def test_create_invalid_algorithm_type(self):
        """Test that creating an algorithm with invalid type raises KeyError."""
        with pytest.raises(KeyError) as excinfo:
            registry.create("nonexistent_type", "some_name")
        assert "nonexistent_type" in str(excinfo.value)
        assert "not registered" in str(excinfo.value)

    def test_create_invalid_algorithm_name(self):
        """Test that creating an algorithm with invalid name raises KeyError."""
        with pytest.raises(KeyError) as excinfo:
            registry.create("scf_solver", "nonexistent_algorithm")
        assert "nonexistent_algorithm" in str(excinfo.value)
        assert "not found" in str(excinfo.value)

    def test_create_different_algorithm_types(self):
        """Test creating algorithms of different types."""
        # Test active space selector
        active_space = registry.create("active_space_selector", "qdk_autocas_eos")
        assert active_space is not None
        assert active_space.type_name() == "active_space_selector"

        # Test hamiltonian constructor
        ham = registry.create("hamiltonian_constructor", "qdk")
        assert ham is not None
        assert ham.type_name() == "hamiltonian_constructor"

        # Test qubit mapper
        mapper = registry.create("qubit_mapper", "qdk")
        assert mapper is not None
        assert mapper.type_name() == "qubit_mapper"


class TestRegistryCachingWarnings:
    """Test cache fallback warnings emitted by the algorithm wrapper."""

    def test_cache_fallback_warns_when_hash_is_missing(self, tmp_path):
        """A missing hash method falls back to running the algorithm with a warning."""

        class AlgorithmWithoutHash:
            def run(self, *args, **kwargs):
                return args, kwargs

        algorithm = registry._AlgorithmWrapper(AlgorithmWithoutHash())

        with pytest.warns(UserWarning, match="does not expose a compatible hash method"):
            result = algorithm.run("input", cache=tmp_path, option=True)

        assert result == (("input",), {"option": True})

    def test_cache_fallback_warns_when_hash_signature_rejects_arguments(self, tmp_path):
        """A hash TypeError falls back to running the algorithm with a warning."""

        class AlgorithmWithNarrowHash:
            def hash(self):
                return "hash"

            def run(self, *args, **kwargs):
                return args, kwargs

        algorithm = registry._AlgorithmWrapper(AlgorithmWithNarrowHash())

        with pytest.warns(UserWarning, match="with the provided arguments"):
            result = algorithm.run("input", cache=tmp_path, option=True)

        assert result == (("input",), {"option": True})

    def test_cache_round_trip_numpy_scalar_and_array_result(self, tmp_path):
        """Cache an algorithm result containing a NumPy scalar and array."""

        class NumpyResultAlgorithm:
            calls = 0

            def hash(self):
                """Return a stable run hash."""
                return "numpy_result"

            def run(self):
                """Return a NumPy scalar and array result."""
                self.calls += 1
                return np.float32(1.25), np.array([1.0, 2.0], dtype=np.float32)

            def type_name(self):
                """Return the test algorithm type."""
                return "test_algorithm"

            def name(self):
                """Return the test algorithm name."""
                return "numpy_result"

            def settings(self):
                """Return empty algorithm settings."""
                settings = MagicMock()
                settings.to_dict.return_value = {}
                return settings

        implementation = NumpyResultAlgorithm()
        algorithm = registry._AlgorithmWrapper(implementation)

        algorithm.run(cache=tmp_path)
        energy, state = algorithm.run(cache=tmp_path)

        assert implementation.calls == 1
        assert energy == 1.25
        assert type(energy) is float
        np.testing.assert_array_equal(state, np.array([1.0, 2.0], dtype=np.float32))


class TestRegistryAvailable:
    """Test the available function in the registry module."""

    def test_available_returns_dict_when_no_type_specified(self):
        """Test that available returns a dict when called without arguments."""
        all_algorithms = registry.available()
        assert isinstance(all_algorithms, dict)
        assert len(all_algorithms) > 0

        # Check some expected algorithm types exist
        expected_types = ["scf_solver", "active_space_selector", "hamiltonian_constructor"]
        for expected_type in expected_types:
            assert expected_type in all_algorithms

    def test_available_returns_list_for_specific_type(self):
        """Test that available returns a list when called with a specific type."""
        scf_solvers = registry.available("scf_solver")
        assert isinstance(scf_solvers, list)
        assert len(scf_solvers) > 0
        assert "qdk" in scf_solvers

        effective_hamiltonian_constructors = registry.available("effective_hamiltonian_constructor")
        assert isinstance(effective_hamiltonian_constructors, list)
        assert "qdk_ducc" in effective_hamiltonian_constructors

    def test_available_returns_empty_list_for_unknown_type(self):
        """Test that available returns empty list for unknown algorithm type."""
        result = registry.available("nonexistent_type")
        assert isinstance(result, list)
        assert len(result) == 0

    def test_available_all_types_have_algorithms(self):
        """Test that all algorithm types have at least one algorithm available."""
        all_algorithms = registry.available()
        for algorithm_type, algorithms in all_algorithms.items():
            assert isinstance(algorithms, list), f"Expected list for {algorithm_type}"
            if algorithm_type == "geometry_optimizer" and not algorithms:
                continue  # geomeTRIC-backed optimizer is optional
            if algorithm_type == "multi_configuration_scf" and not PYSCF_AVAILABLE:
                continue
            assert len(algorithms) > 0, f"No algorithms available for {algorithm_type}"

    def test_available_algorithms_can_be_created(self):
        """Test that all available algorithms can actually be created."""
        # Test a few algorithm types
        test_types = ["scf_solver", "hamiltonian_constructor", "qubit_mapper"]
        for algorithm_type in test_types:
            algorithms = registry.available(algorithm_type)
            for algorithm_name in algorithms:
                # Should be able to create each algorithm
                alg = registry.create(algorithm_type, algorithm_name)
                assert alg is not None
                assert alg.type_name() == algorithm_type


class TestRegistryPrintSettings:
    """Test the print_settings function in the registry module."""

    def test_print_settings_produces_output(self, capsys):
        """Test that print_settings produces output."""
        registry.print_settings("scf_solver", "qdk")
        captured = capsys.readouterr()
        assert len(captured.out) > 0
        # Check for table formatting
        assert "-" in captured.out

    def test_print_settings_with_custom_width(self, capsys):
        """Test print_settings with custom character width."""
        registry.print_settings("scf_solver", "qdk", characters=80)
        captured = capsys.readouterr()
        assert len(captured.out) > 0

    def test_print_settings_invalid_type(self):
        """Test that print_settings raises KeyError for invalid algorithm type."""
        with pytest.raises(KeyError) as excinfo:
            registry.print_settings("nonexistent_type", "some_name")
        assert "nonexistent_type" in str(excinfo.value)
        assert "not registered" in str(excinfo.value)

    def test_print_settings_different_algorithms(self, capsys):
        """Test print_settings for different algorithm types."""
        # Test for hamiltonian constructor
        registry.print_settings("hamiltonian_constructor", "qdk")
        captured = capsys.readouterr()
        assert len(captured.out) > 0

        # Test for active space selector
        registry.print_settings("active_space_selector", "qdk_autocas_eos")
        captured = capsys.readouterr()
        assert len(captured.out) > 0


class TestRegistryInspectSettings:
    """Test the inspect_settings function in the registry module."""

    def test_inspect_settings_returns_list_of_tuples(self):
        """Test that inspect_settings returns correct data structure."""
        settings_info = registry.inspect_settings("scf_solver", "qdk")
        assert isinstance(settings_info, list)
        assert len(settings_info) > 0

        # Check tuple structure
        for item in settings_info:
            assert isinstance(item, tuple)
            assert len(item) == 5
            name, python_type, _default, _description, _limits = item
            assert isinstance(name, str)
            assert isinstance(python_type, str)
            # default can be any type
            # description can be str or None
            # limits can be any type or None

    def test_inspect_settings_has_expected_fields(self):
        """Test that inspect_settings returns settings with expected fields."""
        settings_info = registry.inspect_settings("scf_solver", "qdk")
        setting_names = [item[0] for item in settings_info]
        # Check for some expected settings
        expected_settings = ["max_iterations", "convergence_threshold"]
        for expected in expected_settings:
            assert expected in setting_names, f"Expected setting '{expected}' not found"

    def test_inspect_settings_invalid_type(self):
        """Test that inspect_settings raises KeyError for invalid algorithm type."""
        with pytest.raises(KeyError) as excinfo:
            registry.inspect_settings("nonexistent_type", "some_name")
        assert "nonexistent_type" in str(excinfo.value)

    def test_inspect_settings_different_algorithms(self):
        """Test inspect_settings for different algorithm types."""
        # Test hamiltonian constructor
        ham_settings = registry.inspect_settings("hamiltonian_constructor", "qdk")
        assert len(ham_settings) > 0
        # Test active space selector
        active_space_settings = registry.inspect_settings("active_space_selector", "qdk_autocas_eos")
        assert len(active_space_settings) > 0

    def test_inspect_settings_limits_format(self):
        """Test that limits in inspect_settings have correct format."""
        settings_info = registry.inspect_settings("scf_solver", "qdk")
        for name, _python_type, _default, _description, limits in settings_info:
            if limits is not None:
                # Limits can be tuple (for ranges) or list (for allowed values)
                assert isinstance(limits, tuple | list), f"Unexpected limits type for {name}: {type(limits)}"


def _all_registered_pairs() -> list[tuple[str, str]]:
    """All (algorithm_type, algorithm_name) pairs known to the registry."""
    pairs: list[tuple[str, str]] = []
    available = registry.available()
    assert isinstance(available, dict)
    for atype, names in available.items():
        for name in names:
            pairs.append((atype, name))
    return pairs


_REGISTERED_PAIRS = _all_registered_pairs()


@pytest.mark.parametrize(
    ("algorithm_type", "algorithm_name"),
    _REGISTERED_PAIRS,
    ids=[f"{t}/{n}" for t, n in _REGISTERED_PAIRS],
)
def test_all_registered_algorithms_expose_aliases(algorithm_type: str, algorithm_name: str):
    """Every registered algorithm exposes its canonical name and lookup aliases."""
    try:
        algorithm = registry.create(algorithm_type, algorithm_name)
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"cannot instantiate {algorithm_type}/{algorithm_name}: {exc}")

    aliases = algorithm.aliases()

    assert isinstance(aliases, list)
    assert algorithm.name() == algorithm_name
    assert algorithm.name() in aliases
    for alias in aliases:
        if alias != algorithm.name():
            assert alias not in registry.available(algorithm_type)
        assert registry.create(algorithm_type, alias).name() == algorithm.name()


@pytest.mark.parametrize(
    ("algorithm_type", "algorithm_name"),
    _REGISTERED_PAIRS,
    ids=[f"{t}/{n}" for t, n in _REGISTERED_PAIRS],
)
def test_all_registered_algorithms_expose_hash(algorithm_type: str, algorithm_name: str):
    """Every registered algorithm exposes its content-hash method."""
    try:
        algorithm = registry.create(algorithm_type, algorithm_name)
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"cannot instantiate {algorithm_type}/{algorithm_name}: {exc}")

    assert callable(algorithm.hash)


@pytest.mark.parametrize(
    ("algorithm_type", "algorithm_name"),
    _REGISTERED_PAIRS,
    ids=[f"{t}/{n}" for t, n in _REGISTERED_PAIRS],
)
class TestStringSettingsHaveGuidance:
    """Every string-typed setting must expose a description or an allowed-values list."""

    def test_string_settings_have_description_or_allowed_values(self, algorithm_type: str, algorithm_name: str):
        try:
            info = registry.inspect_settings(algorithm_type, algorithm_name)
        except (ImportError, RuntimeError) as exc:
            pytest.skip(f"cannot instantiate {algorithm_type}/{algorithm_name}: {exc}")

        offenders: list[str] = []
        for sname, ptype, _default, desc, limits in info:
            if ptype != "str":
                continue
            has_desc = isinstance(desc, str) and bool(desc.strip())
            has_allowed_list = isinstance(limits, list) and len(limits) > 0
            if not (has_desc or has_allowed_list):
                offenders.append(f"  {sname!r}: description={desc!r}, limits={limits!r} (type={type(limits).__name__})")

        assert not offenders, (
            f"String-typed settings in {algorithm_type}/{algorithm_name} must expose either "
            f"a description or an allowed-values list (was a tuple used instead of a list?):\n" + "\n".join(offenders)
        )


def _string_settings_with_allowed_values() -> list[tuple[str, str, str, list[str]]]:
    """Collect (algorithm_type, algorithm_name, setting_name, allowed_values) for all string settings with options."""
    cases: list[tuple[str, str, str, list[str]]] = []
    for atype, aname in _REGISTERED_PAIRS:
        try:
            info = registry.inspect_settings(atype, aname)
        except (ImportError, RuntimeError):
            continue
        for sname, ptype, _default, _desc, limits in info:
            if ptype == "str" and isinstance(limits, list) and len(limits) > 0:
                cases.append((atype, aname, sname, limits))
    return cases


_STRING_SETTINGS_WITH_OPTIONS = _string_settings_with_allowed_values()


@pytest.mark.parametrize(
    ("algorithm_type", "algorithm_name", "setting_name", "allowed_values"),
    _STRING_SETTINGS_WITH_OPTIONS,
    ids=[f"{t}/{n}.{s}" for t, n, s, _ in _STRING_SETTINGS_WITH_OPTIONS],
)
class TestAllowedStringValuesAccepted:
    """Every advertised string option must be accepted by the algorithm's settings without error."""

    def test_each_allowed_value_can_be_set(
        self, algorithm_type: str, algorithm_name: str, setting_name: str, allowed_values: list[str]
    ):
        try:
            algo = registry.create(algorithm_type, algorithm_name)
        except (ImportError, RuntimeError) as exc:
            pytest.skip(f"cannot instantiate {algorithm_type}/{algorithm_name}: {exc}")

        for value in allowed_values:
            algo.settings().set(setting_name, value)
            assert algo.settings().get(setting_name) == value, (
                f"{algorithm_type}/{algorithm_name}: setting {setting_name!r} to {value!r} "
                f"did not persist (got {algo.settings().get(setting_name)!r})"
            )


class TestRegistryRegisterUnregister:
    """Test the register and unregister functions in the registry module."""

    def test_register_and_create_custom_algorithm(self):
        """Test registering a custom algorithm and creating it."""

        class CustomTestScf(ScfSolver):
            def name(self):
                return "custom_test_scf_v1"

            def _run_impl(self, structure, charge, spin_multiplicity):
                # Minimal implementation for testing
                pass

        # Register the custom algorithm
        registry.register(lambda: CustomTestScf())

        # Should now be able to create it
        scf = registry.create("scf_solver", "custom_test_scf_v1")
        assert scf is not None
        assert scf.name() == "custom_test_scf_v1"

        # Clean up
        registry.unregister("scf_solver", "custom_test_scf_v1")

    def test_register_custom_algorithm_appears_in_available(self):
        """Test that registered custom algorithm appears in available list."""

        class CustomTestScf2(ScfSolver):
            def name(self):
                return "custom_test_scf_v2"

            def _run_impl(self, structure, charge, spin_multiplicity):
                pass

        # Register
        registry.register(lambda: CustomTestScf2())

        # Should appear in available list
        available_scf = registry.available("scf_solver")
        assert "custom_test_scf_v2" in available_scf

        # Clean up
        registry.unregister("scf_solver", "custom_test_scf_v2")

    def test_register_duplicate_name_preserves_original(self):
        """A C++ factory rejects a duplicate name without replacing its owner."""

        class FirstCustomTestScf(ScfSolver):
            """First SCF implementation claiming the test name."""

            registration_owner = "first"

            def name(self):
                """Return the shared test name."""
                return "duplicate_custom_test_scf"

            def _run_impl(self, structure, charge, spin_multiplicity):
                """Provide the minimal implementation required by the base class."""

        class SecondCustomTestScf(ScfSolver):
            """Second SCF implementation claiming the test name."""

            registration_owner = "second"

            def name(self):
                """Return the shared test name."""
                return "duplicate_custom_test_scf"

            def _run_impl(self, structure, charge, spin_multiplicity):
                """Provide the minimal implementation required by the base class."""

        registry.register(FirstCustomTestScf)
        try:
            with pytest.raises(DuplicateRegistrationError, match="already exists in registry"):
                registry.register(SecondCustomTestScf)

            registered = registry.create("scf_solver", "duplicate_custom_test_scf")
            assert registered.registration_owner == "first"
        finally:
            registry.unregister("scf_solver", "duplicate_custom_test_scf")

    def test_python_factory_rejects_duplicate_name(self):
        """A Python factory rejects a duplicate name without replacing its owner."""

        class FirstAlgorithm:
            """First Python algorithm claiming the test name."""

            registration_owner = "first"

            def type_name(self):
                """Return a type owned by a Python factory."""
                return "expectation_estimator"

            def name(self):
                """Return the shared test name."""
                return "duplicate_python_algorithm"

            def aliases(self):
                """Return the canonical name as the sole alias."""
                return [self.name()]

            def settings(self):
                """Return the settings stub required during creation."""
                return MagicMock()

        class SecondAlgorithm(FirstAlgorithm):
            """Second Python algorithm claiming the test name."""

            registration_owner = "second"

        registry.register(FirstAlgorithm)
        try:
            with pytest.raises(DuplicateRegistrationError, match="already exists in registry"):
                registry.register(SecondAlgorithm)

            registered = registry.create("expectation_estimator", "duplicate_python_algorithm")
            assert registered.registration_owner == "first"
        finally:
            registry.unregister("expectation_estimator", "duplicate_python_algorithm")

    def test_python_factory_resolves_aliases_without_registering_them(self):
        """Aliases resolve at creation time without becoming registry entries."""

        class AliasedAlgorithm:
            """Python algorithm with a primary name and an alias."""

            registration_owner = "first"

            def type_name(self):
                """Return a type owned by a Python factory."""
                return "expectation_estimator"

            def name(self):
                """Return the primary test name."""
                return "aliased_python_algorithm"

            def aliases(self):
                """Return the canonical name and additional test alias."""
                return [self.name(), "python_algorithm_alias"]

            def settings(self):
                """Return the settings stub required during creation."""
                return MagicMock()

        class ReplacementAlgorithm(AliasedAlgorithm):
            """Replacement implementation using the same name and alias."""

            registration_owner = "replacement"

        registry.register(AliasedAlgorithm)
        try:
            assert "aliased_python_algorithm" in registry.available("expectation_estimator")
            assert "python_algorithm_alias" not in registry.available("expectation_estimator")
            assert registry.create("expectation_estimator", "python_algorithm_alias").registration_owner == "first"

            registry.unregister("expectation_estimator", "aliased_python_algorithm")
            registry.register(ReplacementAlgorithm)

            replacement = registry.create("expectation_estimator", "python_algorithm_alias")
            assert replacement.registration_owner == "replacement"
        finally:
            registry.unregister("expectation_estimator", "aliased_python_algorithm")

    def test_python_factory_alias_lookup_only_constructs_selected_algorithm(self):
        """Alias lookup does not construct unrelated registered algorithms."""
        construction_counts = {"first": 0, "second": 0}

        class FirstAlgorithm:
            """Unrelated algorithm whose construction count is tracked."""

            def __init__(self):
                construction_counts["first"] += 1

            def type_name(self):
                return "expectation_estimator"

            def name(self):
                return "first_counted_algorithm"

            def aliases(self):
                return [self.name(), "first_counted_alias"]

            def settings(self):
                return MagicMock()

        class SecondAlgorithm(FirstAlgorithm):
            """Algorithm selected by alias."""

            def __init__(self):
                construction_counts["second"] += 1

            def name(self):
                return "second_counted_algorithm"

            def aliases(self):
                return [self.name(), "second_counted_alias"]

        registry.register(FirstAlgorithm)
        registry.register(SecondAlgorithm)
        try:
            counts_after_registration = construction_counts.copy()

            selected = registry.create("expectation_estimator", "second_counted_alias")

            assert selected.name() == "second_counted_algorithm"
            assert construction_counts == {
                "first": counts_after_registration["first"],
                "second": counts_after_registration["second"] + 1,
            }
        finally:
            registry.unregister("expectation_estimator", "first_counted_algorithm")
            registry.unregister("expectation_estimator", "second_counted_algorithm")

    def test_builtin_registration_resolves_nested_algorithm_ref(self):
        """Built-in registration resolves nested algorithms without recursive construction."""
        sparse = registry.create(
            "state_prep",
            "sparse_isometry",
            dense_state_prep=AlgorithmRef("state_prep", "dense_pure_state"),
        )

        dense_ref = sparse.settings().get("dense_state_prep")
        dense = registry.create(dense_ref.algorithm_type, dense_ref.algorithm_name)

        assert dense.name() == "dense_pure_state"

    def test_python_factory_rejects_duplicate_alias(self):
        """Registration rejects an alias owned by another implementation."""

        class AliasedAlgorithm:
            """Python algorithm with a primary name and an alias."""

            def type_name(self):
                """Return a type owned by a Python factory."""
                return "expectation_estimator"

            def name(self):
                """Return the primary test name."""
                return "aliased_python_algorithm"

            def aliases(self):
                """Return the canonical name and additional test alias."""
                return [self.name(), "python_algorithm_alias"]

            def settings(self):
                """Return the settings stub required during creation."""
                return MagicMock()

        class ConflictingAlgorithm(AliasedAlgorithm):
            """Python algorithm claiming the registered alias."""

            def name(self):
                """Return an otherwise-unused primary name."""
                return "conflicting_python_algorithm"

            def aliases(self):
                """Return a fresh canonical name and occupied alias."""
                return [self.name(), "python_algorithm_alias"]

        registry.register(AliasedAlgorithm)
        try:
            with pytest.raises(DuplicateRegistrationError, match="python_algorithm_alias"):
                registry.register(ConflictingAlgorithm)

            assert "conflicting_python_algorithm" not in registry.available("expectation_estimator")
        finally:
            registry.unregister("expectation_estimator", "aliased_python_algorithm")

    def test_python_factory_rejects_missing_canonical_name_alias(self):
        """Python registration enforces that aliases include the canonical name."""

        class InvalidAliasesAlgorithm:
            def type_name(self):
                return "expectation_estimator"

            def name(self):
                return "invalid_python_aliases"

            def aliases(self):
                return ["other_name"]

        with pytest.raises(ValueError, match="must include its canonical name"):
            registry.register(InvalidAliasesAlgorithm)

    def test_cpp_factory_rejects_missing_canonical_name_alias(self):
        """C++ registration enforces that aliases include the canonical name."""

        class InvalidAliasesScf(ScfSolver):
            def name(self):
                return "invalid_cpp_aliases"

            def aliases(self):
                return ["other_name"]

            def _run_impl(self, structure, charge, spin_multiplicity):
                pass

        with pytest.raises(ValueError, match="must include its canonical name"):
            registry.register(InvalidAliasesScf)

    def test_unregister_custom_algorithm(self):
        """Test unregistering a custom algorithm."""

        class CustomTestScf3(ScfSolver):
            def name(self):
                return "custom_test_scf_v3"

            def _run_impl(self, structure, charge, spin_multiplicity):
                pass

        # Register and verify it exists
        registry.register(lambda: CustomTestScf3())
        available_before = registry.available("scf_solver")
        assert "custom_test_scf_v3" in available_before

        # Unregister
        registry.unregister("scf_solver", "custom_test_scf_v3")

        # Should no longer be available
        available_after = registry.available("scf_solver")
        assert "custom_test_scf_v3" not in available_after

    def test_unregister_invalid_type(self):
        """Test that unregister raises KeyError for invalid algorithm type."""
        with pytest.raises(KeyError) as excinfo:
            registry.unregister("nonexistent_type", "some_name")
        assert "nonexistent_type" in str(excinfo.value)

    def test_register_invalid_algorithm_type(self):
        """Test that registering an algorithm with invalid type raises KeyError."""

        class FakeAlgorithm:
            def type_name(self):
                return "nonexistent_type"

        with pytest.raises(KeyError):
            registry.register(lambda: FakeAlgorithm())


class TestRegistryFactoryRegistration:
    """Test the register_factory and unregister_factory functions."""

    def test_register_factory_duplicate(self):
        """Test that registering a duplicate factory raises DuplicateRegistrationError."""
        # ScfSolverFactory is already registered
        with pytest.raises(DuplicateRegistrationError, match="already registered"):
            registry.register_factory(ScfSolverFactory)

    def test_unregister_factory_invalid_type(self):
        """Test that unregister_factory raises KeyError for invalid type."""
        with pytest.raises(KeyError) as excinfo:
            registry.unregister_factory("nonexistent_factory_type")
        assert "not registered" in str(excinfo.value)


class TestRegistryQiskitPlugins:
    """Test that Qiskit plugins are registered in the registry."""

    def test_registered_qiskit_plugins(self):
        """Test that qiskit plugins are registered when available."""
        state_prep_algorithms = registry.available("state_prep")
        circuit_executors = registry.available("circuit_executor")
        qubit_mappers = registry.available("qubit_mapper")

        # Test Qiskit state prep plugin
        if QDK_CHEMISTRY_HAS_QISKIT:
            assert "qiskit_regular_isometry" in state_prep_algorithms, "Qiskit state prep plugin not found in registry"
            # Verify it can be created
            state_prep = registry.create("state_prep", "qiskit_regular_isometry")
            assert state_prep is not None
            assert state_prep.name() == "qiskit_regular_isometry"
        else:
            assert "qiskit_regular_isometry" not in state_prep_algorithms, (
                "Qiskit state prep plugin should not be registered when Qiskit is unavailable"
            )

        # Test Qiskit Aer simulator
        if QDK_CHEMISTRY_HAS_QISKIT_AER:
            assert "qiskit_aer_simulator" in circuit_executors, "Qiskit Aer simulator not found in registry"
            # Verify it can be created
            executor = registry.create("circuit_executor", "qiskit_aer_simulator")
            assert executor is not None
            assert executor.name() == "qiskit_aer_simulator"
        else:
            assert "qiskit_aer_simulator" not in circuit_executors, (
                "Qiskit Aer simulator should not be registered when Qiskit Aer is unavailable"
            )

        # Test Qiskit Nature qubit mapper
        if QDK_CHEMISTRY_HAS_QISKIT_NATURE:
            assert "qiskit" in qubit_mappers, "Qiskit Nature qubit mapper not found in registry"
            # Verify it can be created
            mapper = registry.create("qubit_mapper", "qiskit")
            assert mapper is not None
            assert mapper.name() == "qiskit"
        else:
            assert "qiskit" not in qubit_mappers, (
                "Qiskit Nature qubit mapper should not be registered when Qiskit Nature is unavailable"
            )
