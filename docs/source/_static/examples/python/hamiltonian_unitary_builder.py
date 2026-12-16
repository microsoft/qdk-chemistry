"""Time evolution builder usage examples."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

################################################################################
# start-cell-create
from qdk_chemistry.algorithms import create

# Create a time evolution builder
trotter = create("hamiltonian_unitary_builder", "trotter")
# end-cell-create
################################################################################

################################################################################
# start-cell-configure-trotter
# Configure a second-order Trotter builder with automatic step count
trotter = create("hamiltonian_unitary_builder", "trotter")
trotter.settings().set("order", 2)
trotter.settings().set("target_accuracy", 1e-3)
trotter.settings().set("error_bound", "commutator")
# end-cell-configure-trotter
################################################################################

################################################################################
# start-cell-configure-qdrift
# Configure qDRIFT with a fixed seed for reproducibility
qdrift = create("hamiltonian_unitary_builder", "qdrift")
qdrift.settings().set("num_samples", 500)
qdrift.settings().set("seed", 42)
qdrift.settings().set("merge_duplicate_terms", True)
qdrift.settings().set("commutation_type", "qubit_wise")
# end-cell-configure-qdrift
################################################################################

################################################################################
# start-cell-configure-pr
# Configure partially randomized builder
pr = create("hamiltonian_unitary_builder", "partially_randomized")
pr.settings().set("weight_threshold", 0.1)
pr.settings().set("trotter_order", 2)
pr.settings().set("num_random_samples", 200)
pr.settings().set("seed", 42)
# end-cell-configure-pr
################################################################################

################################################################################
# start-cell-run
import numpy as np
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import Structure

# 1. Setup molecule
coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
symbols = ["H", "H"]
structure = Structure(coords, symbols=symbols)

# 2. SCF
scf_solver = create("scf_solver")
E_scf, wfn_scf = scf_solver.run(
    structure, charge=0, spin_multiplicity=1, basis_or_guess="sto-3g"
)

# 3. Hamiltonian construction
hamiltonian_constructor = create("hamiltonian_constructor")
hamiltonian = hamiltonian_constructor.run(wfn_scf.get_orbitals())

# 4. Qubit mapping
from qdk_chemistry.data import MajoranaMapping

n_spin_orbitals = 2 * hamiltonian.get_orbitals().get_num_molecular_orbitals()
qubit_mapper = create("qubit_mapper")
qubit_ham = qubit_mapper.run(
    hamiltonian, MajoranaMapping.jordan_wigner(n_spin_orbitals)
)

# 5. Build time evolution unitary
trotter = create("hamiltonian_unitary_builder", "trotter", order=2, time=0.1)
evolution = trotter.run(qubit_ham)

print(f"Container type: {evolution.get_container_type()}")
print(f"Number of qubits: {evolution.get_num_qubits()}")
print(evolution.get_summary())
# end-cell-run
################################################################################

################################################################################
# start-cell-list-implementations
from qdk_chemistry.algorithms import registry

# List all registered time evolution builder implementations
implementations = registry.available("hamiltonian_unitary_builder")
print(implementations)  # e.g. ['trotter', 'qdrift', 'partially_randomized', 'lcu']
# end-cell-list-implementations
################################################################################

################################################################################
# start-cell-configure-lcu
from qdk_chemistry.algorithms import create

# Create an LCU block encoding builder
lcu = create("hamiltonian_unitary_builder", "lcu")

# Configure for qubitization (quantum walk operator)
lcu.settings().set("quantum_walk", True)
lcu.settings().set("power", 1)
# end-cell-configure-lcu
################################################################################

################################################################################
# start-cell-run-lcu
import numpy as np
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import Structure

# 1. Setup molecule
coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
symbols = ["H", "H"]
structure = Structure(coords, symbols=symbols)

# 2. SCF
scf_solver = create("scf_solver")
E_scf, wfn_scf = scf_solver.run(
    structure, charge=0, spin_multiplicity=1, basis_or_guess="sto-3g"
)

# 3. Hamiltonian construction
hamiltonian_constructor = create("hamiltonian_constructor")
hamiltonian = hamiltonian_constructor.run(wfn_scf.get_orbitals())

# 4. Qubit mapping
from qdk_chemistry.data import MajoranaMapping

n_spin_orbitals = 2 * hamiltonian.get_orbitals().get_num_molecular_orbitals()
qubit_mapper = create("qubit_mapper")
qubit_ham = qubit_mapper.run(
    hamiltonian, MajoranaMapping.jordan_wigner(n_spin_orbitals)
)

# 5. Build LCU block encoding with quantum walk
lcu = create("hamiltonian_unitary_builder", "lcu", quantum_walk=True)
unitary = lcu.run(qubit_ham)

print(f"Container type: {unitary.get_container_type()}")
print(f"Number of qubits: {unitary.get_num_qubits()}")
print(unitary.get_summary())
# end-cell-run-lcu
################################################################################

################################################################################
# start-cell-lcu-prepare
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import AlgorithmRef

# Load the PREPARE amplitudes with alias sampling instead of dense state preparation
psp_mapper = create(
    "circuit_mapper",
    "prepare_select_prepare",
    prepare=AlgorithmRef("state_prep", "alias_sampling", bits_precision=6),
)
lcu_circuit = psp_mapper.run(unitary)
print(lcu_circuit.estimate()["logicalCounts"])
# end-cell-lcu-prepare
################################################################################

# start-cell-qsvt-window
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.qsvt import (
    synthesize_qsvt_phases,
)
from qdk_chemistry.data import QubitOperator

# In blocked Jordan-Wigner order these are the two closed-shell H2/STO-3G determinants.
# In the reduced one-qubit basis |0> is the Hartree-Fock determinant.
pair_indices = [0b0101, 0b1010]
pair_h = qubit_ham.to_matrix()[np.ix_(pair_indices, pair_indices)]
energies, eigenvectors = np.linalg.eigh(pair_h)
center = energies[0]  # Known here only to validate this small example.
shifted = QubitOperator(
    ["I", "X", "Y", "Z"],
    np.array(
        [
            pair_h.trace().real / 2 - center,
            pair_h[0, 1].real,
            -pair_h[0, 1].imag,
            (pair_h[0, 0] - pair_h[1, 1]).real / 2,
        ]
    ),
)

plan = synthesize_qsvt_phases([0.5, 0.0, -0.5])  # p(x) = 1 - x**2
filter_rep = create(
    "hamiltonian_unitary_builder", "qsvt", phases=list(plan.phases)
).run(shifted)
filter_circuit = create("circuit_mapper", "qsvt").run(filter_rep)
scale = filter_rep.get_container().input_scale
print(
    f"Window center: {center:.5f} Ha; half-amplitude half-width: {scale / np.sqrt(2):.5f} Ha"
)
print("Per-attempt logical counts:", filter_circuit.estimate().logical_counts)
# end-cell-qsvt-window

# start-cell-qsvt-success
response = 1 - ((energies - center) / scale) ** 2
filtered_state = eigenvectors @ (response * eigenvectors[0].conj())
success = np.linalg.norm(filtered_state) ** 2
conditional_hf = abs(filtered_state[0]) ** 2 / success
print(f"Initial ground-state overlap squared: {abs(eigenvectors[0, 0]) ** 2:.5f}")
print(
    f"Ideal attempts per success: {1 / success:.3f}; BE calls per success: {filter_rep.get_container().num_queries / success:.3f}"
)

shots = 1024
counts = (
    create("circuit_executor", "qdk_sparse_state_simulator", seed=42)
    .run(filter_circuit, shots)
    .bitstring_counts
)
success_bits = filter_circuit.metadata.success_zero_qubits
kept = {
    bits: count
    for bits, count in counts.items()
    if all(bits[-1 - index] == "0" for index in success_bits)
}
accepted = sum(kept.values())
print(f"Success: predicted {success:.4f}, observed {accepted / shots:.4f}")
if accepted:
    observed_hf = (
        sum(count for bits, count in kept.items() if bits[-1] == "0") / accepted
    )
    print(
        f"Conditional Hartree-Fock overlap squared: predicted {conditional_hf:.4f}, observed {observed_hf:.4f}"
    )
# end-cell-qsvt-success
