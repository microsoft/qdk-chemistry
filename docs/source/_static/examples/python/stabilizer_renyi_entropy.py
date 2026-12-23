"""Known-state and molecular examples of real stabilizer 2-Renyi entropy."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

# start-cell-setup
from math import isfinite, log2

import numpy as np
from numpy.typing import NDArray
from qdk_chemistry import algorithms
from qdk_chemistry.data import (
    Configuration,
    ModelOrbitals,
    StateVectorContainer,
    Structure,
    Wavefunction,
)


def create_qubit_wavefunction(coefficients: NDArray[np.float64]) -> Wavefunction:
    """Represent a small mathematical qubit state using public configuration APIs."""
    num_qubits = coefficients.size.bit_length() - 1
    configurations = [
        Configuration.from_bitstring(format(x, f"0{num_qubits}b")[::-1])
        for x in range(coefficients.size)
    ]
    return Wavefunction(
        StateVectorContainer(coefficients, configurations, ModelOrbitals(num_qubits))
    )


# end-cell-setup

# start-cell-known-states
sre_calculator = algorithms.create("stabilizer_renyi_entropy", "replica")
h_state = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8)])
two_h_states = np.kron(h_state, h_state)
entangled_magic = np.empty_like(two_h_states)
# CNOT: qubit zero controls a flip of qubit one.
for x, amplitude in enumerate(two_h_states):
    entangled_magic[x ^ ((x & 1) << 1)] = amplitude

known_states = [
    ("Plus", np.array([1.0, 1.0]) / np.sqrt(2), 0.0),
    ("H", h_state, log2(4 / 3)),
    ("Bell Phi+", np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2), 0.0),
    ("Bell Phi-", np.array([1.0, 0.0, 0.0, -1.0]) / np.sqrt(2), 0.0),
    ("Bell Psi+", np.array([0.0, 1.0, 1.0, 0.0]) / np.sqrt(2), 0.0),
    ("Bell Psi-", np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2), 0.0),
    ("H tensor H", two_h_states, 2 * log2(4 / 3)),
    ("CNOT(H tensor H)", entangled_magic, 2 * log2(4 / 3)),
]
for name, coefficients, expected in known_states:
    entropy = sre_calculator.run(create_qubit_wavefunction(coefficients))
    np.testing.assert_allclose(entropy, expected, atol=1e-12, rtol=0)
    print(f"{name}: M2 = {entropy:.12f} bits; expected {expected:.12f}")
# end-cell-known-states

# start-cell-h2
structure = Structure.from_xyz("""\
2
H2 at 0.740848 angstrom
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740848
""")
_, mean_field = algorithms.create("scf_solver").run(
    structure, charge=0, spin_multiplicity=1, basis_or_guess="sto-3g"
)
hamiltonian = algorithms.create("hamiltonian_constructor").run(
    mean_field.get_orbitals()
)
energy, ground_state = algorithms.create(
    "multi_configuration_calculator", "macis_cas"
).run(hamiltonian, 1, 1)
h2_entropy = sre_calculator.run(ground_state)
print(f"H2 CAS(2,2)/STO-3G energy: {energy:.10f} Eh")
print(f"H2 stabilizer Renyi entropy: {h2_entropy:.12f} bits")
# end-cell-h2

original_coefficients = ground_state.get_coefficients().copy()
original_hash = ground_state.content_hash()
original_determinants = ground_state.get_active_determinants()


# start-cell-truncation
def truncate_by_cutoff(wavefunction: Wavefunction, cutoff: float) -> Wavefunction:
    """Keep amplitudes strictly above a cutoff using QDK's count-based truncation."""
    if not isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and non-negative.")
    coefficients = np.asarray(wavefunction.get_coefficients())
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("coefficients must be finite.")
    keep = int(np.count_nonzero(np.abs(coefficients) > cutoff))
    if keep == 0:
        raise ValueError("The cutoff removes every coefficient.")
    return wavefunction.truncate(max_determinants=keep)


cutoff = 1e-2
truncated_state = truncate_by_cutoff(ground_state, cutoff)
truncated_entropy = sre_calculator.run(truncated_state)
print(f"H2 after caller-side cutoff {cutoff:g}: M2 = {truncated_entropy:.12f} bits")
# end-cell-truncation

magnitudes = np.abs(original_coefficients)
boundary = float(np.min(magnitudes[magnitudes > 0]))
for selected_cutoff in (0.0, boundary, float(np.max(magnitudes))):
    selected = magnitudes > selected_cutoff
    if not np.any(selected):
        try:
            truncate_by_cutoff(ground_state, selected_cutoff)
        except ValueError as error:
            assert str(error) == "The cutoff removes every coefficient."
        else:
            raise AssertionError("An empty cutoff selection must raise ValueError.")
        continue
    retained_state = truncate_by_cutoff(ground_state, selected_cutoff)
    expected_coefficients = original_coefficients[selected]
    expected_norm = np.linalg.norm(expected_coefficients)
    expected_by_bits = {
        tuple(determinant.to_bits(4)): coefficient / expected_norm
        for determinant, coefficient, keep in zip(
            original_determinants, original_coefficients, selected, strict=True
        )
        if keep
    }
    retained_by_bits = {
        tuple(determinant.to_bits(4)): coefficient
        for determinant, coefficient in zip(
            retained_state.get_active_determinants(),
            retained_state.get_coefficients(),
            strict=True,
        )
    }
    assert retained_by_bits.keys() == expected_by_bits.keys()
    np.testing.assert_allclose(
        list(retained_by_bits.values()),
        [expected_by_bits[bits] for bits in retained_by_bits],
        atol=1e-14,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        np.linalg.norm(retained_state.get_coefficients()), 1.0, atol=1e-14, rtol=0
    )

for invalid_cutoff in (-1.0, np.nan, np.inf):
    try:
        truncate_by_cutoff(ground_state, invalid_cutoff)
    except ValueError as error:
        assert str(error) == "cutoff must be finite and non-negative."
    else:
        raise AssertionError("An invalid cutoff must raise ValueError.")

invalid_coefficients = original_coefficients.copy()
invalid_coefficients[0] = np.nan
invalid_state = Wavefunction(
    StateVectorContainer(
        invalid_coefficients,
        original_determinants,
        ground_state.get_orbitals(),
        "electrons",
    )
)
try:
    truncate_by_cutoff(invalid_state, 0.0)
except ValueError as error:
    assert str(error) == "coefficients must be finite."
else:
    raise AssertionError(
        "Non-finite coefficients must be rejected before native truncation."
    )

np.testing.assert_array_equal(ground_state.get_coefficients(), original_coefficients)
assert ground_state.content_hash() == original_hash
