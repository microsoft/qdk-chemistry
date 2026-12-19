Controlled circuit mapper
=========================

The :class:`~qdk_chemistry.algorithms.ControlledCircuitMapper` algorithm in QDK/Chemistry converts a :class:`~qdk_chemistry.data.UnitaryRepresentation` into a *controlled* quantum circuit.
Following QDK/Chemistry's :doc:`algorithm design principles <../design/index>`, it takes a :class:`~qdk_chemistry.data.UnitaryRepresentation` as input and produces a :class:`~qdk_chemistry.data.Circuit` as output.
Control and target qubit indices are configured via settings.

Overview
--------

Controlled unitaries — operations of the form :math:`C\text{-}U` that apply :math:`U` to a target register conditioned on the state of a control qubit — are a building block in many quantum algorithms.
Mathematically, for a single control qubit the controlled unitary acts as:

.. math::

   C\text{-}U \;=\; |0\rangle\langle 0| \otimes I \;+\; |1\rangle\langle 1| \otimes U

That is, the target register is left unchanged when the control is :math:`|0\rangle` and :math:`U` is applied when the control is :math:`|1\rangle`.

The :class:`~qdk_chemistry.algorithms.ControlledCircuitMapper` synthesises these controlled operations from the abstract :class:`~qdk_chemistry.data.UnitaryRepresentation` representation produced by a :doc:`HamiltonianUnitaryBuilder <hamiltonian_unitary_builder>`.
This is a core component of algorithms such as :doc:`PhaseEstimation <phase_estimation>`, which requires repeated controlled applications :math:`C\text{-}U^{2^k}`.

The mapper takes inputs:

1. A :class:`~qdk_chemistry.data.UnitaryRepresentation` — produced by a :doc:`HamiltonianUnitaryBuilder <hamiltonian_unitary_builder>`

Control and target qubit indices are configured via the mapper's settings (``control_indices`` and ``target_indices``).

The resulting :class:`~qdk_chemistry.data.Circuit` implements the controlled unitary and can be executed by a :doc:`CircuitExecutor <circuit_executor>`.


Using the ControlledCircuitMapper
---------------------------------

.. note::
   This algorithm is currently available only in the Python API.

This section demonstrates how to create, configure, and run the circuit mapper.

Input requirements
~~~~~~~~~~~~~~~~~~

The :class:`~qdk_chemistry.algorithms.ControlledCircuitMapper` requires:

UnitaryRepresentation
   A :class:`~qdk_chemistry.data.UnitaryRepresentation` specifying the unitary to be controlled.

Settings
   ``control_indices`` (list of int): Which qubits serve as controls (default: ``[0]``).
   ``target_indices`` (list of int): Which qubits the unitary acts on (default: auto-filled).

.. _compact-formula-mappers:

.. rubric:: Compact product-formula support

:ref:`Compact product-formula containers <compact-product-formulas>` are supported by :class:`~qdk_chemistry.algorithms.circuit_mapper.PauliSequenceMapper` and :class:`~qdk_chemistry.algorithms.controlled_circuit_mapper.ControlledPauliSequenceMapper`.
They execute ``prefix_terms`` and ``suffix_terms`` once, preserving the body's symbolic ``step_reps``; declared layers do not cross these segment boundaries.
The :ref:`CSWAP mapper <cswap-pauli-sequence-mapper>` also supports nonempty prefix and suffix terms, subject to independent section-wise vacuum validation.

.. rubric:: Standalone Pauli evolution placement

Use placement when estimating a machine with fewer compute slots than logical qubits in the evolution.
Comparing memory reads and writes at different capacities shows how much data movement a smaller compute area requires without changing the circuit.
For the uncontrolled mapper, ``create("circuit_mapper", "pauli_sequence", compute_capacity=N)`` limits the compute area to ``N`` qubits and uses least-recently-used placement during direct Q# resource estimation.
As in the standard and unary phase-estimation builders, only ``-1`` (the default) disables placement; zero and values below ``-1`` are rejected so that an invalid capacity cannot silently disable it.
The mapper counts the first repeated Pauli step separately before extrapolating its steady-state memory traffic.
Composable operations do not inherit this setting; configure placement on the enclosing circuit instead.

Placement is an estimation execution policy, not part of the gate-level circuit identity.
For these mapper circuits, serialization and persisted caches retain QIR rather than the Q# factory, so they do not retain this placement configuration.
For placement-aware estimates after loading saved data, rebuild the circuit with the configured mapper and estimate that live circuit directly.

.. rubric:: Creating a mapper

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/circuit_mapper.py
      :language: python
      :start-after: # start-cell-create
      :end-before: # end-cell-create

.. rubric:: Running the mapper

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/circuit_mapper.py
      :language: python
      :start-after: # start-cell-run
      :end-before: # end-cell-run


Available implementations
-------------------------

You can discover available implementations programmatically:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/circuit_mapper.py
      :language: python
      :start-after: # start-cell-list-implementations
      :end-before: # end-cell-list-implementations


.. _pauli-sequence-mapper:

Pauli sequence mapper
~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"pauli_sequence"`` (default)

Given a time-evolution unitary expressed as a :class:`~qdk_chemistry.data.PauliProductFormulaContainer` — a sequence of exponentiated Pauli terms :math:`e^{-i\theta_j P_j}` — this mapper constructs a controlled version by:

1. Rotating each Pauli operator :math:`P_j` into the Z basis
2. Entangling the target qubits with a CNOT ladder
3. Applying a controlled :math:`R_z(2\theta_j)` rotation from the control qubit
4. Uncomputing the basis rotations and entangling operations

.. note::
   The current implementation supports a single control qubit.

When the :class:`~qdk_chemistry.data.PauliProductFormulaContainer` supplies ``layer_offsets``,
the mapper interleaves controlled-rotation decompositions into two rotation rounds
per declared disjoint layer. These boundaries originate in the unitary builder;
the mapper does not infer layers from supports or merge neighboring layers.
Term order, signed angles, and symbolic repetitions are preserved, and identity
terms retain their phase on the control. Without layer metadata, each controlled
exponential is completed separately.

This can reduce logical rotation depth without extra ancillas or a different
mapper selection. Shared-control CNOTs remain serial in a two-qubit-gate model,
so the rotation-depth improvement is not a guarantee of constant total gate depth.

.. rubric:: Hamming-weight phasing

With ``use_hamming_weight_phasing``, terms of a declared layer with exactly equal nonzero angles,
such as the uniform bonds of an Ising or Heisenberg lattice, are phased together with
Hamming-weight phasing :cite:`Kan2025`: an adder tree writes their Hamming weight into scratch
qubits, and a few controlled rotations on it replace the per-term rotations. Phasing a formula
without ``layer_offsets`` raises a :class:`ValueError`. Phasing is off by default.
Both controlled Pauli mappers estimate one representative phased step by default.
With memory placement enabled, standard QPE requests every phased step explicitly because scratch qubit placement can change between steps.
For a custom enclosing circuit that enables placement, set ``placement_enabled=True`` on the controlled mapper to request the same behavior.
Standard QPE preserves this request even when its own ``compute_capacity`` is ``-1``.
This flag does not allocate memory or change the standalone circuit's placement policy.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``use_hamming_weight_phasing``
     - bool
     - Whether to phase each layer's equal-angle rotations through Hamming-weight registers. Pays off only when layers hold many equal angles. Default is False.
   * - ``max_hamming_weight_phasing_batch_size``
     - int
     - Largest batch phased through one register; -1 (default) means no cap. A smaller cap needs fewer scratch qubits, and a cap one below a power of two, such as 7 or 15, saves a place value per batch. Ignored when phasing is off.

.. _cswap-pauli-sequence-mapper:

Controlled SWAP Pauli sequence mapper
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"cswap_pauli_sequence"``

This mapper avoids controlling every gate. It allocates an internal *vacuum* register in
:math:`|0\ldots0\rangle`, conditionally swaps it with the system register, applies the
**uncontrolled** evolution to the vacuum register, and uncomputes the swap.
When the control is :math:`|0\rangle` the evolution hits the vacuum and the system is untouched;
when it is :math:`|1\rangle` the system is parked in the vacuum register and evolved.
For an :math:`n`-qubit system, an additional :math:`n`-qubit vacuum register and two layers of
:math:`n` controlled-:math:`\mathrm{SWAP}` gates replace a fully controlled evolution circuit.
This mapper applies to **particle-conserving** Hamiltonians only. It relies on
:math:`|0\ldots0\rangle` staying in its own particle-number sector.

The :math:`|0\rangle` branch picks up :math:`U|0\ldots0\rangle = e^{i\varphi_0}|0\ldots0\rangle`
with :math:`\varphi_0 = -E_0 t` and :math:`E_0 = \langle 0\ldots0|H|0\ldots0\rangle`.
Only the diagonal (:math:`I`/:math:`Z`) terms of the product formula phase the vacuum, so
:math:`\varphi_0` is known classically. The mapper cancels it with a phase gate
:math:`R_1(\varphi_0) = \mathrm{diag}(1, e^{i\varphi_0})` on the control, giving a genuine
controlled-:math:`U` up to a global phase for any :math:`E_0`.

.. rubric:: Why grouping is required

The vacuum must remain an eigenstate of the evolution, which is exactly what particle
conservation buys: :math:`H` cannot connect :math:`|0\ldots0\rangle` to any other occupation
number. Leaked amplitude entangles the vacuum register with the control and destroys the control
coherence, losing the very phase the algorithm is trying to measure.

For a molecular Hamiltonian every fermionic term (:math:`a_p^\dagger a_q` and
:math:`a_p^\dagger a_r^\dagger a_s a_q`) annihilates the vacuum. A single Pauli string is unitary
and cannot, so the cancellation survives Trotterization only when the strings coming from one
fermionic term are exponentiated as one contiguous block:

.. math::

   U|0\ldots0\rangle = e^{-it\sum_i P_i}|0\ldots0\rangle
   \approx \prod_i e^{-it P_i}|0\ldots0\rangle = |0\ldots0\rangle .

The :ref:`vacuum-annihilating term grouper <algorithms-term-grouper>` (factory name
``"vacuum_annihilating"``) supports :class:`~qdk_chemistry.data.LayeredPartition`: terms within
each outer group commute and each group preserves the vacuum, with disjoint-support layers. It preserves
compatible incoming groups and layers, repairing group boundaries when needed to keep cancellation
partners together. For flat or unpartitioned inputs, it constructs disjoint layers from Pauli supports.

The mapper validates its input product formula and raises a :class:`ValueError` when the
ordering is not vacuum preserving, rather than returning a wrong result.

.. important::

   Compact formulas support nonempty ``prefix_terms`` and ``suffix_terms``; each executes once around the repeated body inside the same CSWAP sandwich.
   The prefix, body, and suffix are independently validated for vacuum preservation, sharing one leakage tolerance across repetition counts ``1``, ``step_reps``, and ``1``.

.. rubric:: Hamming-weight phasing

With ``use_hamming_weight_phasing``, HWP is supported for formulas built from a
:class:`~qdk_chemistry.data.LayeredPartition`, as in the
:ref:`Pauli sequence mapper <pauli-sequence-mapper>`. The evolution on the vacuum register is
uncontrolled, since the swap sandwich supplies the control.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``use_hamming_weight_phasing``
     - bool
     - Whether to phase each layer's equal-angle rotations through Hamming-weight registers. Pays off only when layers hold many equal angles. Default is False.
   * - ``max_hamming_weight_phasing_batch_size``
     - int
     - Largest batch phased through one register; -1 (default) means no cap. A smaller cap needs fewer scratch qubits, and a cap one below a power of two, such as 7 or 15, saves a place value per batch. Ignored when phasing is off.
   * - ``vacuum_preservation_tolerance``
     - float
     - Absolute tolerance on the total amplitude the full evolution may leak out of the vacuum (default ``1e-9``).

.. rubric:: Worked example

Take the two-mode Hamiltonian

.. math::

   H = a_0^\dagger a_1 + a_1^\dagger a_0 + a_0^\dagger a_0
     = \tfrac12 (XX + YY) + \tfrac12 (I - Z_0),
   \qquad H|00\rangle = 0 .

For one Trotter step at :math:`\Delta t = \pi/2`, the interleaved ordering ``XX, Z0, YY, I``
splits the ``XX``/``YY`` pair and gives

.. math::

   U_{\text{interleaved}}|00\rangle
   = \tfrac{1-i}{2}|00\rangle + \tfrac{-1+i}{2}|11\rangle ,
   \qquad
   \bigl|\langle 11|U_{\text{interleaved}}|00\rangle\bigr|^2 = \tfrac12 ,

so half of the vacuum amplitude leaks. Keeping the partners together instead gives

.. math::

   U_{\text{grouped}}
   = e^{-i\frac{\pi}{4}(I - Z_0)}\, e^{-i\frac{\pi}{4}(XX + YY)},
   \qquad
   U_{\text{grouped}}|00\rangle = |00\rangle .

.. rubric:: End-to-end usage

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/circuit_mapper.py
      :language: python
      :start-after: # start-cell-cswap
      :end-before: # end-cell-cswap

.. _hubbard-plaquette-mapper:

Hubbard plaquette mapper
~~~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"hubbard_plaquette"``

:class:`~qdk_chemistry.algorithms.controlled_circuit_mapper.ControlledHubbardPlaquetteMapper` maps the ``HubbardPlaquetteContainer`` from the ``"hubbard_plaquette"`` :doc:`HamiltonianUnitaryBuilder <hamiltonian_unitary_builder>` to a singly-controlled Q# circuit.
Each layer of the plaquette step is a tower of same-angle :math:`R_z` rotations, which the mapper synthesizes with Hamming-weight phasing :cite:`Kan2025`: an adder tree writes the tower's Hamming weight into a scratch register, which by default is added into a catalyst, a generalized phase gradient, so that one rotation replaces the per-term rotations. The alternative :math:`R_z` ladder applies one rotation per place value of the weight instead.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``use_hamming_weight_phasing``
     - bool
     - Whether to phase each tower of same-angle rotations through a Hamming-weight register. When False, every term is its own rotation. Default is True.
   * - ``max_hamming_weight_phasing_batch_size``
     - int
     - Largest tower of same-angle rotations phased through one Hamming-weight register. A smaller cap needs fewer scratch qubits, and a cap one below a power of two, such as 7 or 15, saves a place value per batch. Ignored when ``use_hamming_weight_phasing`` is False. When set to -1 (default), there is no cap.
   * - ``hamming_weight_phasing_method``
     - str
     - How each Hamming weight is phased: ``"catalyst"`` (default) adds it into a catalyst, a generalized phase gradient prepared once for the interaction layers and once for the hopping layers, and ``"rz_ladder"`` synthesizes each place value as its own :math:`R_z`. Ignored when ``use_hamming_weight_phasing`` is False.

.. _controlled-sossa-mapper:

SOSSA quantum walk mapper
~~~~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Factory name: ``"sossa"``

:class:`~qdk_chemistry.algorithms.controlled_circuit_mapper.ControlledSOSSAMapper`
completes and controls the walk of a :ref:`SOSSA block encoding <sossa-builder>`
for native standard QPE.

It shares the :ref:`oracle and lookup settings <sossa-mapper-settings>` with
the uncontrolled ``circuit_mapper`` / ``sossa`` used by unary QPE.

See :ref:`release-v2.4.0` for a complete input-construction example:

.. literalinclude:: ../../../_static/examples/python/release_notes_v2_4.py
   :language: python
   :start-after: # start-cell-standard-sossa
   :end-before: # end-cell-standard-sossa

Unitary synthesis for explicit matrices
---------------------------------------

The ``unitary_synthesis_dense`` and ``unitary_synthesis_block_sparse`` implementations of ``circuit_mapper`` synthesize an uncontrolled circuit from a real orthogonal matrix or isometry :math:`M`.
Wrap the matrix in a :class:`~qdk_chemistry.data.UnitaryMatrixContainer` and pass that container to :class:`~qdk_chemistry.data.UnitaryRepresentation`.
Use ``mapper.run(unitary)`` to return a :class:`~qdk_chemistry.data.Circuit`.

.. rubric:: Omitting the right factor

The dense mapper can omit the input-side factor :math:`V` so that an earlier circuit can apply it instead.
Before angle rounding, the remaining circuit implements :math:`M V^{\mathsf{T}}` on the specified inputs.
Build it from the same decomposition that supplies :math:`V`, because a separate call to ``run`` can choose a different basis:

.. code-block:: python

   import numpy as np

   from qdk_chemistry.algorithms import create
   from qdk_chemistry.data import UnitaryMatrixContainer, UnitaryRepresentation

   matrix = np.array([[0.6, -0.6], [0.8, 0.8], [0.8, -0.8], [0.6, 0.6]]) / np.sqrt(2)
   unitary = UnitaryRepresentation(UnitaryMatrixContainer(matrix))
   mapper = create("circuit_mapper", "unitary_synthesis_dense", omit_right_factor=True)
   result = mapper.synthesize(unitary)
   circuit = mapper.circuit_from_synthesis(result)
   right_factor = result["rightFactor"]

.. rubric:: Rotation precision

Both mappers use ``rotation_bit_precision`` bits per rotation angle (default 10).
With :math:`b` bits, each :math:`R_y` angle is rounded to the nearest multiple of :math:`4\pi/2^b` radians.
The maximum rounding error of :math:`2\pi/2^b` radians applies to one rotation, not the whole circuit.

Larger matrices can require more rotation layers, and rounding errors can accumulate across layers and across successive circuits.
For example, when preparing a matrix product state, check the fidelity of the full state as you increase the precision, not just the fidelity at one site.
Rupprecht and Wölk used 15 bits for the resource estimates in Table I :cite:`Rupprecht2026`.

.. rubric:: Lookup workspace

For lookups with deferred sign corrections, the mapper minimizes the Toffoli count and breaks ties in favor of fewer scratch qubits.
To limit scratch space, set ``max_swap_address_bits`` to a positive cap or to ``0`` for plain selection.
The default (``-1``) imposes no cap.

.. warning::
   The synthesized circuit corrects signs based on measurement results.
   Compiling those decisions to Quantum Intermediate Representation (QIR) can require substantial time and memory even for a few target qubits.
   Both mappers warn when building a circuit with four or more target qubits.
   ``Circuit.get_qir()``, ``content_hash()``, JSON and HDF5 serialization, and the QDK full-state executor can all trigger compilation.
   For resource estimates, use ``Circuit.estimate()`` directly on the mapper output to avoid compiling QIR.

Related classes
---------------

- :class:`~qdk_chemistry.data.UnitaryRepresentation`: The underlying unitary representation (input)
- :class:`~qdk_chemistry.data.Circuit`: Output circuit
- :doc:`HamiltonianUnitaryBuilder <hamiltonian_unitary_builder>`: Produces the :class:`~qdk_chemistry.data.UnitaryRepresentation` that this mapper consumes

Further reading
---------------

- The above examples can be downloaded as a complete `Python <../../../_static/examples/python/circuit_mapper.py>`_ script.
- :doc:`PhaseEstimation <phase_estimation>`: Uses the circuit mapper to build controlled-:math:`U` operations
- :doc:`HamiltonianUnitaryBuilder <hamiltonian_unitary_builder>`: Constructs the input unitaries
- :doc:`Settings <settings>`: Configuration settings for algorithms
- :doc:`Factory Pattern <factory_pattern>`: Understanding algorithm creation
