State preparation
=================

The :class:`~qdk_chemistry.algorithms.StatePreparation` algorithm in QDK/Chemistry constructs quantum circuits that load classical representations of target wavefunctions onto qubits.
Following QDK/Chemistry's :doc:`algorithm design principles <../design/index>`, it takes a :class:`~qdk_chemistry.data.Wavefunction` instance as input and produces a :class:`~qdk_chemistry.data.Circuit` as output.
The output circuit, when executed, prepares the qubit register in a state that encodes the input wavefunction.

Overview
--------

The :class:`~qdk_chemistry.algorithms.StatePreparation` module provides tools for constructing quantum circuits that load classical representations of wavefunctions (e.g., a Slater determinant or a linear combination thereof, represented by the `Wavefunction` class)  onto qubits. It supports multiple approaches for state preparation, allowing users to choose the method best suited to their problem. Each approach is designed to efficiently encode quantum states for chemistry applications.

For details on individual methods and their technical implementations, see the `Available implementations`_ section below.

Using the StatePreparation
--------------------------

.. note::
   This algorithm is currently available only in the Python API.

This section demonstrates how to create, configure, and run a state preparation.
The ``run`` method returns a circuit object that, when executed, loads the input wavefunction onto a qubit register.

Input requirements
~~~~~~~~~~~~~~~~~~

The :class:`~qdk_chemistry.algorithms.StatePreparation` requires the following input:

Wavefunction
   A :class:`~qdk_chemistry.data.Wavefunction` instance containing the quantum state to be loaded onto qubits. This is typically obtained from a multi-configuration calculation using the :doc:`MultiConfigurationCalculator <mc_calculator>`. The method with which this encoding is achieved is implementation dependent.


.. rubric:: Creating a state preparation algorithm

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-create
      :end-before: # end-cell-create

.. rubric:: Configuring settings

Settings can be modified using the ``settings()`` object.
See `Available implementations`_ below for implementation-specific options.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-configure
      :end-before: # end-cell-configure

.. rubric:: Running the calculation

Once configured, the :class:`~qdk_chemistry.algorithms.StatePreparation` can be used to generate a quantum circuit from a :class:`~qdk_chemistry.data.Wavefunction`.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-run
      :end-before: # end-cell-run

Available implementations
-------------------------

QDK/Chemistry's :class:`~qdk_chemistry.algorithms.StatePreparation` provides a unified interface for state preparation methods.
You can discover available implementations programmatically:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-list-implementations
      :end-before: # end-cell-list-implementations

.. _sparse-isometry:
.. _sparse-isometry-gf2x:

Sparse Isometry
~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"sparse_isometry"``

This method is an optimized approach that leverages sparsity in the target wavefunction. It is a modification of the original sparse isometry work in :cite:`Malvetti2021`, and is native to QDK/Chemistry, described in :cite:`Chen2026`. By working only with the non-zero amplitudes, it substantially reduces circuit depth and gate count compared with dense methods, and is especially efficient for wavefunctions with sparse amplitude structure.

.. rubric:: How it works

A wavefunction built from :math:`d` determinants is written as

.. math::

   \left| \psi \right\rangle = \sum_{j=1}^{d} c_j \left| b_j \right\rangle ,
   \qquad b_j \in \{0,1\}^{n} ,

where each :math:`b_j` is the occupation bitstring of one determinant on :math:`n` qubits. For chemically relevant states :math:`d \ll 2^{n}`, so all but a vanishing fraction of the :math:`2^{n}` amplitudes are zero. Dense methods still pay for every one of them; the sparse isometry pays only for the :math:`d` that matter.

The support is collected into a binary matrix :math:`M \in \mathrm{GF}(2)^{n \times d}` whose columns are the determinant bitstrings. The algorithm then proceeds in four steps:

1. **Reduce.** Gaussian elimination over :math:`\mathrm{GF}(2)` brings :math:`M` to row echelon form of rank :math:`r \le n`. Elimination is preceded by two simplifications: duplicate rows are cancelled against each other, and all-ones rows are cleared. When the reduced matrix is diagonal, an additional cascade removes one further row, so the final reduced width may be smaller than :math:`r`.

2. **Record.** Every row operation used in the reduction is tracked. A row addition over :math:`\mathrm{GF}(2)` is exactly a :term:`CNOT` on the qubit register and a row negation is exactly an ``X`` gate, so the elimination sequence is itself a Clifford circuit :math:`E` satisfying :math:`E \cdot M = M_{\mathrm{ref}}`.

3. **Prepare.** The amplitudes :math:`c_j` are loaded onto the remaining reduced rows by a nested state-preparation algorithm selected with the ``dense_state_prep`` setting.

4. **Recovery.** Replaying the recorded operations in reverse applies :math:`E^{-1}`, mapping the reduced basis states back onto the original determinant bitstrings :math:`b_j`.

The cost is therefore governed by :math:`d` and the reduced width rather than by :math:`2^{n}`, and step 3 is the only part that is exponential in that smaller register.

.. rubric:: Binary encoding

Setting ``binary_encoding`` to ``True`` replaces step 3 when :math:`m = \lceil \log_2 d \rceil` is smaller than the number of rows left after reduction. It constructs a one-to-one map from the :math:`d` determinants into the :math:`2^m` basis states of an :math:`m`-qubit dense register, so the nested preparation runs on that smaller amplitude vector.

The compression circuit is synthesized in two stages:

* **Diagonal encoding.** The pivot block of the reduced matrix is an identity, i.e. a *unary* encoding that spends one qubit per determinant. A staircase of :term:`CNOT` gates normalizes it, and a divide-and-conquer cascade of :term:`CNOT` and Toffoli gates then folds the unary pattern into a binary counter, collapsing the pivot columns onto the :math:`m` dense rows.

* **Non-pivot processing.** The remaining columns carry no pivot and are handled in power-of-two batches. Each batch emits an address-controlled lookup block that writes the correct binary label into the dense register conditioned on the sparse indicator rows, and then clears those rows. The synthesizer costs a single lookup against a split into smaller chunks and keeps whichever needs fewer Toffoli gates.

Once both stages complete, every sparse row is guaranteed to hold :math:`\left| 0 \right\rangle`, so the state lives entirely in the dense register. The amplitudes are prepared there, and the whole compression circuit is inverted to scatter back to the full register.

Lookup blocks add CCZ operations and need helper qubits. Rather than allocating fresh ancillas, the synthesizer first borrows idle system qubits — those absent from the reduced support — and allocates additional qubits only when that pool is exhausted. The smaller amplitude-loading register therefore does not imply fewer qubits or non-Clifford gates for the complete circuit.

Binary encoding applies only when :math:`m < n_{\mathrm{rows}}`, where :math:`n_{\mathrm{rows}}` is the width left after reduction. Otherwise the algorithm transparently falls back to the standard path described above.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-configure-binary-encoding
      :end-before: # end-cell-configure-binary-encoding

.. note::
   Setting ``measurement_based_uncompute`` to ``True`` uncomputes the helper qubits of each lookup block by measurement and a classically controlled correction rather than by Toffoli gates. This trades Toffoli count for mid-circuit measurement and feedforward, so the resulting circuit requires a target profile that supports adaptive execution.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Setting
     - Type
     - Description
   * - ``binary_encoding``
     - bool
     - Compress the reduced subspace with binary encoding instead of preparing it directly. Best effort: ``True`` requests the encoding rather than guaranteeing it, since it is skipped when :math:`m \ge n_{\mathrm{rows}}` and the standard path is used instead. Default is False.
   * - ``dense_state_prep``
     - AlgorithmRef
     - State preparation algorithm used for the dense subspace. Default is ``dense_pure_state``.
   * - ``include_negative_controls``
     - bool
     - Allow anti-controls as well as controls in the lookup blocks. Default is True.
   * - ``measurement_based_uncompute``
     - bool
     - Uncompute lookup helper qubits by measurement instead of Toffoli gates. Default is False.

This algorithm declares no transpilation settings of its own. Transpilation applies only when
the nested ``dense_state_prep`` algorithm emits a Qiskit circuit, and is configured on that
algorithm:

.. literalinclude:: /_static/examples/python/state_preparation.py
   :language: python
   :start-after: start-cell-configure
   :end-before: end-cell-configure

Dense Pure State
~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"dense_pure_state"``

This method expands the wavefunction into its full amplitude vector and synthesizes that vector exactly. Synthesis is delegated to `PreparePureStateD <https://github.com/microsoft/qdk/blob/main/library/std/src/Std/StatePreparation.qs>`_ from the Q# standard library, which follows the construction of Shende, Bullock, and Markov :cite:`Shende2006`.
Each determinant's coefficient is placed at the index given by its occupation bitstring, giving a dense vector of :math:`2^{n}` real amplitudes that is handed to ``PreparePureStateD``.

.. rubric:: Requirements

The coefficients must be real; a wavefunction with a non-zero imaginary part is rejected. The register is limited to 32 qubits, which bounds the size of the dense amplitude vector.

.. rubric:: Settings

This implementation exposes no settings.

Regular Isometry
~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"qiskit_regular_isometry"``

This method uses regular isometry synthesis via `Qiskit <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.StatePreparation>`_, implementing the isometry-based approach proposed by Matthias Christandl :cite:`Christandl2016`. It provides a general solution for state preparation, and is suitable for cases where a dense representation is required or preferred. Like `Dense Pure State`_ it synthesizes the full amplitude vector, but it is provided through the :ref:`plugin system <plugin-system>` and returns an OpenQASM circuit, which makes it the natural choice for Qiskit-based workflows.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Setting
     - Type
     - Description
   * - ``basis_gates``
     - list[str]
     - Basis gates for transpilation. Default is ["x", "y", "z", "cx", "cz", "id", "h", "s", "sdg", "rz"].
   * - ``transpile``
     - bool
     - Whether to transpile the circuit. Default is True.
   * - ``transpile_optimization_level``
     - int
     - Optimization level for transpilation (0-3). Default is 0.

For more details on how QDK/Chemistry interfaces with external packages, see the :ref:`plugin system <plugin-system>` documentation.

Alias Sampling
~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"alias_sampling"``

This method implements the coherent alias sampling oracle of Babbush et al. :cite:`Babbush2018` (section III.D). Given :math:`L` non-negative coefficients :math:`c_\ell`, it prepares

.. math::

   \sum_{\ell} \sqrt{\tilde{p}_\ell} \left| \ell \right\rangle \left| \mathrm{garbage}_\ell \right\rangle ,
   \qquad \tilde{p}_\ell \approx \frac{c_\ell^2}{\sum_k c_k^2} ,

where :math:`\tilde{p}` is the target distribution discretized to :math:`\mu` bits.

.. warning::
   This is a **block-encoding subroutine, not a general state preparation for algorithms like QPE**. The index register is left entangled with ancilla, so the output is only meaningful inside an :term:`LCU` or qubitization circuit where :math:`\mathrm{PREPARE}^\dagger` later uncomputes the garbage. Negative coefficients are not supported.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Setting
     - Type
     - Description
   * - ``bits_precision``
     - int
     - Number of bits :math:`\mu` for the alias table's keep probabilities, in the range 1 through 30. Default is 10. This setting is not a bound on the complete algorithm's energy error.

QROM-based state preparation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"qrom"``

:class:`~qdk_chemistry.algorithms.state_preparation.qrom_state_prep.QROMStatePreparation`
prepares real amplitudes using multiplexed rotations
:cite:`Shende2006`. Their angles are loaded through quantum read-only memory
(QROM) :cite:`Babbush2018`.
Inputs may have signed real amplitudes; nonzero imaginary parts and
non-finite or all-zero coefficients are rejected.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``rotation_bit_precision``
     - int
     - Angle-table precision, from 1 through 30. Default: 10.
   * - ``allocate_phase_gradient``
     - bool
     - Allocate, prepare, and unprepare the phase-gradient register inside the operation. Default: ``True``.

With ``allocate_phase_gradient=False``, the operation expects an already prepared gradient
after its state register. The returned
:class:`~qdk_chemistry.data.circuit.CircuitMetadata` declares its width in
``num_phase_gradient_ancillas``.
Composing algorithms may configure this setting themselves; the SOSSA
mapper requests a shared outer gradient.

A composing caller must preserve that gradient and exclude it from
reflections about zero. :ref:`Unary QPE <unary-qpe-algorithm>` can initialize
and share a compatible gradient between trial-state preparation and its
block encoding. Standard and iterative QPE do not initialize shared
gradients; use a self-contained preparation for those paths.

Matrix product state
~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"matrix_product_state"``

:class:`~qdk_chemistry.algorithms.state_preparation.matrix_product_state.MatrixProductStatePreparation` prepares a real, right-canonical :class:`~qdk_chemistry.data.MPSContainer`.
If its orthogonality center is set, it must be site zero.
Pass the container wrapped in a :class:`~qdk_chemistry.data.Wavefunction` to ``run``.
The circuit loads the first site and applies an isometry for each remaining site :cite:`Berry2025,Rupprecht2026`.
The last sites hold the virtual bond until those sites are prepared.

The Q# operation supports forward preparation only.
Use iterative or unary phase estimation with this circuit.
Standard phase estimation and amplitude amplification require an adjoint and cannot use it.

Use the same physical basis at every site, with its states in any order: ``('0', '1')`` for spinless fermionic modes or ``('0', 'u', 'd', '2')`` for spatial orbitals.
The input amplitudes multiply creation operators in chain order, with alpha before beta on a doubly occupied site.
The circuit applies the fermionic signs needed to put the modes in Jordan-Wigner order, with all alpha modes before all beta modes for spatial orbitals.
A qubit spin chain has no fermionic signs, so prepare it in identity site order, where the circuit applies none.

The ``unitary_synthesis`` setting defaults to ``unitary_synthesis_dense``.
For tensors with symmetry blocks, select ``unitary_synthesis_block_sparse``:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/state_preparation.py
      :language: python
      :start-after: # start-cell-configure-matrix-product-state
      :end-before: # end-cell-configure-matrix-product-state

Both methods require an adaptive target profile.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``rotation_bit_precision``
     - int
     - Angle precision :math:`b` in bits, from 1 through 30. Default: 10. With :math:`b` bits the maximum rounding error is :math:`2\pi/2^b` radians per Ry. At one bit the rotations cannot transfer amplitude between basis states.
   * - ``unitary_synthesis``
     - algorithm_ref
     - Circuit mapper that synthesizes each site isometry: ``unitary_synthesis_dense`` (default) or ``unitary_synthesis_block_sparse``.
   * - ``allocate_phase_gradient``
     - bool
     - Allocate, prepare, and unprepare the phase-gradient register inside the operation. Default: ``True``.

The preparer overrides these settings of the nested ``unitary_synthesis`` mapper:
``num_input_qubits`` is set per site (the bond register width, fewer for the last sites),
``rotation_bit_precision`` to the preparer's value, and ``allocate_phase_gradient`` to ``False``, so all sites share one phase gradient.
The dense mapper's ``omit_right_factor`` is set to ``True``, and each omitted right factor is absorbed into the site before.
Other mapper settings, such as ``max_swap_address_bits``, keep their configured values.

With ``allocate_phase_gradient=False``, the caller must supply a prepared phase gradient of ``rotation_bit_precision`` qubits after the state register.

Related classes
---------------

- :class:`~qdk_chemistry.data.Wavefunction`: Input wavefunction for circuit construction
- :class:`~qdk_chemistry.data.Circuit`: Output circuit that prepares the wavefunction on qubits

Further reading
---------------

- The above examples can be downloaded as a complete `Python <../../../_static/examples/python/state_preparation.py>`_ script.
- :doc:`ExpectationEstimator <expectation_estimator>`: Estimate the energy of prepared states
- :doc:`QubitMapper <qubit_mapper>`: Map Hamiltonians to qubit operators
- :doc:`Settings <settings>`: Configuration settings for algorithms
- :doc:`Factory Pattern <factory_pattern>`: Understanding algorithm creation
