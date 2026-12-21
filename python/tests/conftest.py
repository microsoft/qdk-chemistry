"""Test configuration and fixtures for QDK/Chemistry Python tests."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import os
import sys

# Disable telemetry before any qdk_chemistry imports.
# Uses setdefault so an explicit env override is still respected.
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "false")

# Force UTF-8 stdout/stderr (Windows cp1252 breaks circuit diagrams).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore

# Non-interactive backend; must precede any matplotlib.pyplot import.
import matplotlib

matplotlib.use("Agg")

import platform as plt
import tempfile
from pathlib import Path

import numpy as np
import pytest
from qdk import TargetProfile
from qdk.qsharp import QSharpError

from qdk_chemistry.algorithms import create
from qdk_chemistry.data import (
    Configuration,
    Hamiltonian,
    MajoranaMapping,
    Orbitals,
    QuantumErrorProfile,
    StateVectorContainer,
    Wavefunction,
)
from qdk_chemistry.utils import Logger
from qdk_chemistry.utils.qsharp import create_qsharp_context

from .helpers import create_fourfold_test_hamiltonian, create_test_orbitals

# Dynamically add the build directory to Python path
# This ensures the _core module can be found regardless of platform
current_dir = Path(__file__).parent
python_dir = current_dir.parent
build_dir = python_dir / "build"

# Find the appropriate lib directory for the current Python version
if build_dir.exists():
    # Get current Python version info
    python_version = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    platform = sys.platform
    machine = plt.machine()

    # Try to find the most specific lib directory
    possible_patterns = [
        f"lib.{platform}-{machine}-{python_version}",
        f"lib.{platform}-{python_version}",
        f"lib.*{python_version}*",
        "lib.*",
    ]

    lib_dir_found = False
    for pattern in possible_patterns:
        for lib_dir in build_dir.glob(pattern):
            if lib_dir.is_dir():
                sys.path.insert(0, str(lib_dir))
                lib_dir_found = True
                break
        if lib_dir_found:
            break


_RUN_SLOW_TESTS = os.getenv("QDK_CHEMISTRY_RUN_SLOW_TESTS", "").lower() in {"1", "true", "yes"}


@pytest.fixture(scope="session", autouse=True)
def isolate_worker_temporary_directory(tmp_path_factory):
    """Keep native basis archive extraction private to each xdist worker."""
    if os.getenv("PYTEST_XDIST_WORKER"):
        with pytest.MonkeyPatch.context() as monkeypatch:
            worker_temp = str(tmp_path_factory.mktemp("native"))
            monkeypatch.setenv("TMPDIR", worker_temp)
            monkeypatch.setenv("TMP", worker_temp)
            monkeypatch.setenv("TEMP", worker_temp)
            yield
    else:
        yield


def pytest_collection_modifyitems(items):
    """Skip slow-marked tests unless QDK_CHEMISTRY_RUN_SLOW_TESTS is set."""
    if _RUN_SLOW_TESTS:
        return

    skip_slow = pytest.mark.skip(reason="Slow test. Set QDK_CHEMISTRY_RUN_SLOW_TESTS=1 to enable.")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


def _with_test_sources(context):
    """Evaluate the test-only Q# sources into *context* and return it."""
    paths = sorted((Path(__file__).parent / "qsharp").glob("*.qs"))
    sources = [path.read_text(encoding="utf-8") for path in paths]
    try:
        context.eval("\n".join(sources))
    except QSharpError as error:
        layout, line = [], 1
        for path, source in zip(paths, sources, strict=True):
            layout.append(f"{path.name} at line {line}")
            line += source.count("\n") + 1
        raise RuntimeError(f"failed to evaluate the Q# test sources ({', '.join(layout)}): {error}") from error
    return context


@pytest.fixture(scope="session")
def qsharp_test_context():
    """Create a shared Q# context containing the test-only sources.

    Building an ``ArithmeticOpTester`` here invalidates earlier testers, so use each one before building the next.
    """
    # Unrestricted: ArithmeticOpTester needs Std.ArithmeticTestUtils, which Adaptive_RIF does not resolve.
    return _with_test_sources(create_qsharp_context(target_profile=TargetProfile.Unrestricted))


@pytest.fixture(scope="session")
def qsharp_uncached_test_context():
    """The test context with resource-estimation caching disabled."""
    return _with_test_sources(create_qsharp_context(target_profile=TargetProfile.Unrestricted, estimate_caching=False))


@pytest.fixture(scope="session")
def qsharp_test_utils(qsharp_test_context):
    """Return the test-only Q# utilities namespace."""
    return qsharp_test_context.code.QDKChemistry.TestUtils


@pytest.fixture
def basic_orbital():
    """Create a basic valid Orbitals object for testing."""
    # Restricted orbitals (3 AOs, 2 MOs)
    coeffs = np.array([[0.85, 0.15], [0.15, -0.85], [0.0, 0.0]])
    energies = np.array([-1.5, 0.8])
    occupations = np.array([2.0, 0.0])
    return Orbitals(coeffs, occupations, energies)


@pytest.fixture
def unrestricted_orbital():
    """Create an unrestricted Orbitals object for testing."""
    # Unrestricted with different alpha/beta channels (open shell)
    alpha_coeffs = np.array([[0.85, 0.15], [0.15, -0.85], [0.0, 0.0]])
    beta_coeffs = np.array([[0.75, 0.25], [0.25, -0.75], [0.0, 0.0]])
    alpha_energies = np.array([-1.5, 0.8])
    beta_energies = np.array([-1.3, 0.9])
    alpha_occupations = np.array([1.0, 0.0])
    beta_occupations = np.array([0.0, 0.0])
    return Orbitals(
        alpha_coeffs,
        beta_coeffs,
        alpha_occupations,
        beta_occupations,
        alpha_energies,
        beta_energies,
    )


@pytest.fixture
def warn_logger():
    """Temporarily set logger to warn level, restoring on teardown."""
    prev_level = Logger.get_global_level()
    Logger.set_global_level("warn")
    yield
    Logger.set_global_level(prev_level)


@pytest.fixture
def temp_directory():
    """Create a temporary directory for file-based tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def test_data_files_path():
    module_dir = Path(__file__).resolve().parent
    test_dir = module_dir / "test_data"
    return test_dir.resolve()


@pytest.fixture
def hamiltonian_4e4o(test_data_files_path):
    """Fixture to create the qubit operator for 4e4o ethylene 2det problem."""
    mapper = create("qubit_mapper", "qdk")
    classical_hamiltonian = Hamiltonian.from_json_file(test_data_files_path / "ethylene_4e4o_2det.hamiltonian.json")
    n_spatial = classical_hamiltonian.get_one_body_integrals()[0].shape[0]
    mapping = MajoranaMapping.jordan_wigner(num_modes=2 * n_spatial)
    return mapper.run(classical_hamiltonian, mapping)


@pytest.fixture
def hamiltonian_10e6o(test_data_files_path):
    """Fixture to create the qubit operator for 10e6o f2 problem."""
    mapper = create("qubit_mapper", "qdk")
    classical_hamiltonian = Hamiltonian.from_json_file(test_data_files_path / "f2_10e6o.hamiltonian.json")
    n_spatial = classical_hamiltonian.get_one_body_integrals()[0].shape[0]
    mapping = MajoranaMapping.jordan_wigner(num_modes=2 * n_spatial)
    return mapper.run(classical_hamiltonian, mapping)


@pytest.fixture(params=[True, False], ids=["rhf", "uhf"])
def fourfold_hamiltonian(request):
    """Random fourfold, non-eightfold Hamiltonian and its independent occupation-basis matrix."""
    return create_fourfold_test_hamiltonian(3, request.param)


@pytest.fixture
def wavefunction_4e4o():
    """Fixture to create the Wavefunction for 4e4o ethylene 2det problem."""
    test_orbitals = create_test_orbitals(4)
    det1 = Configuration.from_spin_half_string("2200")
    det2 = Configuration.from_spin_half_string("2020")
    dets = [det1, det2]
    coeffs = np.array([-0.9837947571031265, 0.17929828748875612])

    container = StateVectorContainer(coeffs, dets, test_orbitals, "electrons")
    return Wavefunction(container)


@pytest.fixture
def wavefunction_10e6o():
    """Fixture to create the Wavefunction for 10e6o f2 problem."""
    test_orbitals = create_test_orbitals(6)
    det1 = Configuration.from_spin_half_string("222220")
    det2 = Configuration.from_spin_half_string("220222")
    det3 = Configuration.from_spin_half_string("222202")
    dets = [det1, det2, det3]
    coeffs = np.array([-0.9731147049456421, 0.22612369393111892, 0.04377037881377919])

    container = StateVectorContainer(coeffs, dets, test_orbitals, "electrons")
    return Wavefunction(container)


@pytest.fixture
def ref_energy_4e4o():
    """Fixture to provide the reference energy for 4e4o problem."""
    return -4.481197462370488


@pytest.fixture
def ref_energy_10e6o():
    """Fixture to provide the reference energy for 10e6o f2 problem."""
    return -33.347803073087476


@pytest.fixture
def simple_error_profile():
    """Fixture to create a simple QuantumErrorProfile."""
    return QuantumErrorProfile(
        name="simple_profile",
        description="A simple test error profile",
        errors={
            "h": {
                "depolarizing_error": 0.01,
            },
            "cx": {
                "depolarizing_error": 0.02,
            },
        },
    )


@pytest.fixture
def simple_error_profile_with_qubit_loss():
    """Fixture to create a simple QuantumErrorProfile with qubit loss."""
    return QuantumErrorProfile(
        name="simple_profile",
        description="A simple test error profile",
        errors={
            "h": {
                "depolarizing_error": 0.01,
                "qubit_loss": 0.01,
            },
            "cx": {
                "depolarizing_error": 0.02,
            },
        },
    )
