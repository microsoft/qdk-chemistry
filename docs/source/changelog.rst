=========
Changelog
=========

For detailed release notes with code examples and feature walkthroughs, see the :doc:`release-notes/index` section.

Version 2.4.0
=============

See :ref:`release-v2.4.0` for full details.

- Double unitary coupled cluster (:term:`DUCC`) effective Hamiltonian construction (``effective_hamiltonian_constructor`` / ``qdk_ducc``) with restricted and unrestricted singles/doubles amplitudes and commutator levels 0 through 2
- Second-order driven similarity renormalization group perturbation theory (:term:`DSRG-PT2`) effective Hamiltonian construction (``effective_hamiltonian_constructor`` / ``qdk_dsrg_pt2``) for single-determinant references, with flow-controlled regularization
- Matrix product state data structures ``MPSSite`` and ``MPSContainer``, including real/complex tensors, optional particle counts and RDMs, and JSON/HDF5 serialization
- Independent auxiliary bases and role-tagged ``AuxiliaryBasisCollection`` values, with ``JFit``, ``JKFit``, ``RIFit``, and ``CABS`` roles
- Four-fold-symmetric two-electron integrals supported by first-party correlation algorithms and qubit-mapping workflows, including downfolded Hamiltonians
- Controlled SOSSA quantum walks for standard QPE, and shared phase-gradient registers in native standard and iterative QPE
- Robust phase estimation (``phase_estimation`` / ``qdk_robust``) with reproducible Hadamard-test schedules for deterministic and randomized time evolution
- Unary-iteration SELECT as the default for LCU PREPARE-SELECT-PREPARE mappers, retaining ``select_method="multi_controlled"`` as an alternative
- Generalized phase-gradient catalysts for Hubbard plaquette Hamming-weight phasing, with ``"rz_ladder"`` retained as an alternative
- Adjointable repeated Pauli evolution and Q# circuit composition
- Optional C++ MACIS ASCI execution contexts, with the ordinary CPU path unchanged

Behavior changes and fixes:

- MCP Apps visualization resources send the required ``appInfo`` field during initialization, fixing widget and scatter-plot startup in MCP Apps hosts
- Python 3.10 is no longer supported; Python 3.11 or newer is required
- Sparse Hamiltonian containers use serialization schema ``0.3.0``; migrate older files with ``python -m qdk_chemistry.migrate`` and explicitly expand symmetry representatives in newly constructed sparse maps
- PySCF references use the Hamiltonian's stored one- and two-electron integrals and core energy; conversions requiring eight-fold symmetry reject more general downfolded integrals
- Native ROHF handles rank-reduced orbital spaces, and four-center/Cholesky construction preserves integral permutation symmetry
- Externally supplied QIR requires explicit full-state-executor opt-in; restored remote jobs use current connection configuration instead of saved connection parameters
- Hardened sparse Hamiltonian loading, basis extraction, and cache paths; guarded infeasible ASCI excitation constraints
- Unary iteration no longer depends on recursive Q# calls, and the molecular QPE tutorial no longer assumes fixed sampled histograms

Packaging and build changes:

- Migrated Python bindings from pybind11 to nanobind; standard CPython 3.11+ shares a ``cp311-abi3`` chemistry wheel per platform/architecture, with an interpreter-specific ``nanobind-backend`` dependency
- Raised the QDK minimum to ``1.34.0``
- Added SeQuant with the BTAS numerical backend and support for installed dependencies in no-fetch source builds
- Parallelized wheel validation, reduced CI cache pressure, and isolated CI reporting from untrusted artifacts

Version 2.3.1
=============

- Fix dependency versions and metadata for component compliance
- Fix Python/Q# interoperability by using concrete types
- Optimize SOSSA lookups with batching and qubit reuse

Version 2.3.0
=============

See :ref:`release-v2.3.0` for full details.

- Double factorization of restricted Cholesky Hamiltonians, with a shared ``DFTHCHamiltonianContainer`` for ordinary DF and general DFTHC data
- Sum-of-squares qubit operators and spectral-amplification block encodings for unary QPE, with an end-to-end simulation and resource-estimation example
- Coherent alias sampling and QROM-based state preparation, including explicit phase-gradient ownership
- Sparse Pauli storage, lattice geometry and labeled graphs, and flavored spin-model Hamiltonians
- Compact product formulas with boundary fusion, layer-preserving orderings, and Hamming-weight phasing in controlled circuit mappers
- A Hubbard plaquette Trotter builder and controlled mapper, and sine-window standard QPE
- ``HamiltonianDescription`` inputs for unitary builders and QPE, including model Hamiltonians without prior Pauli materialization
- Spin-free one-electron X2C in native SCF and Hamiltonian construction
- Azure Quantum circuit execution through the ``azure-quantum`` extra
- Measured bitstring histograms in standard and unary ``QpeResult`` objects

Behavior changes and fixes:

- Product-formula containers use serialization schema ``0.3.0``; migrate older data with ``python -m qdk_chemistry.migrate``
- Phase inversion respects stored unitary powers and exposes ambiguous quantum-walk energy branches instead of silently choosing one
- Controlled QPE sizes work registers from the mapper's declared callable width, including alias-sampling ancillas; custom mappers omitting ``Circuit.num_qubits`` retain legacy allocation with a deprecation warning
- SOSSA JSON loading preserves empty SELECT array shapes, and direct construction/loading rejects non-positive or non-finite normalization
- Corrected ECP integral evaluation and PySCF basis conversion, and BLAS thread handling around GauXC operations
- Vacuum-preserving grouping now supports layered term partitions

Packaging and build changes:

- Raised the QDK minimum from ``1.31.0`` to ``1.33.1``
- Added Linux Arm64 CI coverage
- Moved Q# test helpers out of the installed project and added ExaChem integration coverage to CI

Version 2.2.1
=============

- Raised the ``qdk`` floor to 1.31.0
- Fixed local Copilot plugin installation and MCP Apps
- Hardened the Windows wheel runtime prerequisite: import now raises a clear error when the Visual C++ v14 Redistributable is missing, and installation instructions document the requirement
- Updated the molecular QPE tutorial to the current ``sparse_isometry`` API and added coverage testing it against the published 2.2 wheels

Version 2.2.0
=============

See :ref:`release-v2.2.0` for full details.

- Model Context Protocol server (``qcmcp``) and command-line interface (``qc``) exposing the chemistry pipeline as structured tools, plus installable Copilot skills and MCP-configuration assets
- Remote algorithm execution and result caching: ``run()`` accepts ``remote`` and ``cache`` for serializable arguments and results, backed by a file-based request format and pluggable remote and cache backends
- Remote backend for Microsoft Discovery, installed with the new ``discovery`` extra
- Unary-iteration phase estimation (``phase_estimation`` / ``qdk_unary``) over a qubitized walk; execution currently requires the sparse-state simulator
- Binary encoding for sparse isometry state preparation, reducing the dense amplitude-loading width when :math:`\lceil \log_2 d \rceil` is smaller than the reduced support width, in exchange for lookup ancillas and CCZ operations
- Controlled-SWAP circuit mapper (``controlled_circuit_mapper`` / ``cswap_pauli_sequence``) with a vacuum-annihilating term grouper and an additional system-sized vacuum register
- Amplitude amplification (``amplitude_amplification`` / ``qdk_base``) with a registered QPE subspace-marking oracle
- Gauge-fixing orbital localizer (``qdk_gauge_fixing``) that searches occupation-degenerate blocks for a lower mapped coefficient norm, and an active-space quantum-information orbital localizer (``qdk_active_space_qio``) that optimizes total single-orbital entropy
- ``effective_hamiltonian_constructor`` interface for registering methods that downfold a Hamiltonian onto a target orbital space; no implementation ships in this release
- Mulliken population analysis (``population_analyzer``) and ``Wavefunction.compute_s_squared()``
- Native in-process cube generation for orbitals, with no third-party quantum chemistry package required
- Native Windows wheels for x86-64 and Arm64, subject to the optional-dependency caveats in the release notes
- New tutorial: ground-state molecular energies with quantum phase estimation

Behavior changes:

- The ``state_prep`` implementation ``"sparse_isometry_gf2x"`` is renamed ``"sparse_isometry"``; the old name remains as a deprecated alias
- Orbital cube generation defaults to the native backend instead of PySCF, and default labels are zero-based (orbital ``0`` now writes ``orbital_0000.cube`` instead of ``orbital_0001.cube``)
- :term:`ECP`-adjusted nuclear charges now determine SCF electron counts, nuclear repulsion energies, and Hamiltonian core energies, changing results for systems with effective core potentials; ECP assignments are keyed by atom rather than element, and pre-2.2 cached results for these systems must be cleared
- When a stored one-particle :term:`RDM` does not match its determinant, orbital occupations are now its natural occupation numbers rather than integer mean-field occupations
- Duplicate algorithm, data-class, remote-backend, and cache-backend registrations now raise ``DuplicateRegistrationError`` and preserve the existing registration
- Custom ``DataClass`` subclasses must declare a static ``data_type_name()`` method instead of the former ``_data_type_name`` class attribute
- Supported BLAS backends are temporarily restricted to one thread inside GauXC-backed SCF, gradient, and response operations because nested BLAS threading could cause oversubscription or wrong results

Packaging and build changes:

- The new ``mcp`` extra installs the MCP server dependencies; on Windows Arm64 it is omitted from the ``all`` and ``test`` extras because ``cryptography`` has no native wheel
- The ``jupyter`` extra no longer installs the ``plugins`` extra; plugin backends require explicit opt-in
- Source builds and CI now use Libint2 2.13.1 consistently
- Fixed a BLIS/libFLAME symbol collision in Linux wheel builds

Bug fixes:

- Importing ``qdk_chemistry`` no longer emits the ``MP2NaturalOrbitalLocalizer`` deprecation message, while explicit use of ``qdk_mp2_natural_orbitals`` still warns
- Derived orbitals survive JSON round trips: ``Orbitals.from_json`` returns the concrete type instead of a sliced base ``Orbitals``
- Cache plugin discovery failures are logged instead of being swallowed
- Corrected exponent rendering in the controlled-IQPE tutorial diagram

Version 2.1.0
=============

See :ref:`release-v2.1.0` for full details.

- Geometry optimization as a first-class algorithm type (``geometry_optimizer``), with a geomeTRIC-backed implementation driven by the existing nuclear derivative calculators
- Vendored Q# utilities load into a private ``qdk.Context`` instead of the global interpreter, so importing ``qdk_chemistry`` no longer changes the caller's target profile
- Qiskit extras supported on Python 3.14

Bug fixes:

- Corrected the iterative phase estimation phase convention: for :math:`U = e^{-iHt}` the energy is recovered as :math:`E = -\theta / t`, the feedback phase is negated, and ``QpeResult.bits_msb_first`` is now genuinely most-significant-bit first
- ``QpeResult`` files written by v1 are now upgraded by ``python -m qdk_chemistry.migrate``

Version 2.0.0
=============

See :ref:`release-v2.0.0` for full details and migration guidance.

- Symmetry-blocked storage unifying restricted and unrestricted orbital, integral, and index data
- Consolidated wavefunction containers (``StateVectorContainer``, ``AmplitudeContainer``)
- Nuclear gradients and finite-difference Hessians
- Stabilized SCF and ROHF geometric direct minimization
- Block-encoding/LCU qubitization, Hadamard test, and Zassenhaus product formulas
- Real-time dynamics for driven, time-dependent Hamiltonians
- Fermion-to-qubit mapping carried as data (``MajoranaMapping``), including a Verstraete-Cirac encoding
- Explicit Pauli term grouping and generalized expectation estimation
- Composable standard and iterative phase-estimation circuit builders
- QDK Quantum Resource Estimator integration for generated circuits (``Circuit.estimate`` / ``get_qre_application``)
- Algorithm result caching and data-file migration tooling
- Windows build support with CI

Breaking changes:

- Wavefunction containers consolidated from five classes into two: ``SlaterDeterminantContainer``, ``CasWavefunctionContainer``, and ``SciWavefunctionContainer`` (structurally identical apart from a type tag) merge into ``StateVectorContainer``, distinguished by a stored sector; ``MP2Container`` and ``CoupledClusterContainer`` merge into ``AmplitudeContainer``, distinguished by an ``AmplitudeType`` tag. ``Wavefunction.get_container_type()`` now returns ``"state_vector"`` / ``"amplitude"`` (old names remain as deprecated aliases)
- Serialization schema bumped from ``0.1.0`` to ``0.2.0`` for the ``Orbitals`` / ``ModelOrbitals``, ``CanonicalFourCenterHamiltonianContainer`` / ``SparseHamiltonianContainer`` / ``CholeskyHamiltonianContainer``, ``Wavefunction`` / ``StateVectorContainer``, ``QpeResult``, and ``UnitaryRepresentation`` data classes; ``AmplitudeContainer`` and the top-level ``Hamiltonian`` are unchanged. Upgrade supported files with ``python -m qdk_chemistry.migrate``; v1 ``TimeEvolutionUnitary`` files must be regenerated because they do not store the scale required by v2
- Expectation estimator no longer auto-groups terms
- Qubit mapper takes a ``MajoranaMapping`` instead of an ``encoding`` string
- Silent semantic change: the ``Wavefunction`` accessor ``get_active_two_rdm_spin_dependent()`` now returns blocks as ``(aaaa, aabb, bbbb)`` (was ``(aabb, aaaa, bbbb)``), with the ``aabb`` block in alpha-alpha-beta-beta index order (was alpha-beta-alpha-beta), to match the two-electron integral block order in ``Hamiltonian``; the ``Wavefunction`` constructor takes the same new order. Positional unpacking reads incorrect data until updated
- ``Configuration`` string and bitset constructors replaced by explicit factories
- Phase estimation now uses the ``"qdk_iterative"`` and ``"qdk_standard"`` variants; ``num_bits``, unitary-builder, evolution-time, and controlled-mapper settings belong to the nested ``qpe_circuit_builder`` reference, and the executor is configured through ``circuit_executor``. The v1 ``"qiskit_standard"`` variant is composed from ``"qdk_standard"`` with Qiskit builder and executor references
- Renames (deprecated aliases retained): ``QubitHamiltonian`` to ``QubitOperator``, ``EnergyEstimator`` to ``ExpectationEstimator``, ``TimeEvolutionUnitary`` to ``UnitaryRepresentation``, and ``TimeEvolutionUnitaryContainer`` to ``UnitaryContainer``
- v1 ``Orbitals`` dense accessors deprecated in favor of the symmetry-blocked accessors
- C++ only: FCIDUMP writer, Cholesky container, and ``ModelOrbitals`` constructor changes

Version 1.1.0
=============

See :ref:`release-v1.1.0` for full details.

- Q#-native circuit architecture with lazy QIR compilation
- Model Hamiltonians (Hückel, Hubbard, PPP, Ising, Heisenberg)
- Arbitrary-order Trotter-Suzuki product formulas
- Native ROHF with DIIS acceleration
- Cholesky-based AO→MO integral transformation
- OpenFermion qubit-mapping plugin
- MACIS active-space expansion to 2048 orbitals
- One-shot VVHV orbital localization

Version 1.0.2
=============

- Make qiskit-aer and qiskit-nature optional dependencies
- Loosen matplotlib version requirement to >=3.10.0
- Fixed installation instructions for Ubuntu compatibility
- Improved iQPE demo notebook

Version 1.0.1
=============

- Added support for Python 3.10
- Enhanced INSTALL.md with clearer installation steps

Version 1.0.0
=============

- Initial release of QDK/Chemistry
