Hamiltonian construction
========================

The ``HamiltonianConstructor`` algorithm in QDK/Chemistry constructs electronic Hamiltonians for quantum chemistry calculations.
Following QDK/Chemistry's :doc:`algorithm design principles <../design/index>`, it takes an :doc:`Orbitals <../data/orbitals>` instance as input and produces a :doc:`Hamiltonian <../data/hamiltonian>` instance as output.
It generates the one- and two-electron integrals that define the energy operator for the electronic structure.

Overview
--------

The electronic Hamiltonian describes the energy of a system of electrons in the field of atomic nuclei.
It consists of kinetic energy terms, electron-nucleus attraction terms, and electron-electron repulsion terms.
The ``HamiltonianConstructor`` algorithm computes the matrix elements of this operator in a given orbital basis, which can be the full orbital space or an active subspace.
It always computes the bare operator from the orbitals' basis set, so it cannot recover an :doc:`effective Hamiltonian <effective_hamiltonian_constructor>` from that Hamiltonian's orbitals.

Conversion with :func:`~qdk_chemistry.plugins.pyscf.conversion.hamiltonian_to_scf` uses the
:class:`~qdk_chemistry.data.Hamiltonian` object's stored one- and two-electron integrals and scalar core energy in its molecular-orbital basis,
rather than recomputing integrals from its :class:`~qdk_chemistry.data.Orbitals`.
Molecular and model orbitals with equal integrals therefore give equal PySCF references.
PySCF stores one value per 8-fold permutation class of the two-electron integrals (per pair class for the alpha-beta block),
so integrals without that symmetry, such as downfolded ones, are rejected.
Active-space effective Hamiltonians are not supported by this conversion.
The PySCF reference has no AO basis, so PySCF methods that need one, such as density fitting, do not apply to it;
for those, build the molecule from the orbitals' basis set with :func:`~qdk_chemistry.plugins.pyscf.conversion.basis_to_pyscf_mol`.

Using the HamiltonianConstructor
---------------------------------

This section demonstrates how to create, configure, and run a Hamiltonian construction. The ``run`` method returns a :doc:`Hamiltonian <../data/hamiltonian>` object containing the one- and two-electron integrals.

Input requirements
~~~~~~~~~~~~~~~~~~

The ``HamiltonianConstructor`` requires the following input:

Orbitals
   An :doc:`Orbitals <../data/orbitals>` instance describing the single orbital basis in which to express the many-body Hamiltonian. This object contains information about the molecular structure, basis set, and orbital coefficients.

.. note::

   The Orbitals object carries all the information needed for integral transformation, including the basis set and molecular structure. Active space indices, if present, determine which orbitals are included in the output Hamiltonian.

.. rubric:: Creating a constructor

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-create
      :end-before: # end-cell-create

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-create
      :end-before: // end-cell-create

.. rubric:: Configuring settings

Settings can be modified using the ``settings()`` object.
See `Available implementations`_ below for implementation-specific options.

.. note::
   All orbital indices in QDK/Chemistry are 0-based, following the convention used in most programming languages.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-configure
      :end-before: # end-cell-configure

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-configure
      :end-before: // end-cell-configure

.. rubric:: Running the calculation

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-construct
      :end-before: # end-cell-construct

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-construct
      :end-before: // end-cell-construct

Available implementations
-------------------------

QDK/Chemistry's ``HamiltonianConstructor`` provides a unified interface for Hamiltonian construction methods.
You can discover available implementations programmatically:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-list-implementations
      :end-before: # end-cell-list-implementations

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-list-implementations
      :end-before: // end-cell-list-implementations

QDK (Native)
~~~~~~~~~~~~

.. rubric:: Factory name: ``"qdk"`` (default)

The native QDK/Chemistry implementation for Hamiltonian construction. Transforms molecular orbitals from :term:`AO` to :term:`MO` basis and computes one- and two-electron integrals.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Setting
     - Type
     - Description
   * - ``eri_method``
     - string
     - Method for computing electron repulsion integrals ("direct" or "incore")
   * - ``eri_use_atomics``
     - bool
     - Use atomic accumulation into one shared buffer instead of per-thread private buffers during the :term:`AO` to active :term:`MO` ERI transformation. Reduces peak memory usage for large systems but may be slower. Only affects ``eri_method="direct"``. Default: false
   * - ``relativity``
     - string
     - Relativistic treatment ("", "sf-x2c", or "sf-x2c-contracted"). Default: "" (nonrelativistic)

Relativistic treatment
~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: Setting: ``relativity="sf-x2c"`` or ``relativity="sf-x2c-contracted"``

The ``relativity`` setting selects the relativistic treatment of the Hamiltonian, with the empty string (``""``) retaining the nonrelativistic default.
The ``"sf-x2c"`` and ``"sf-x2c-contracted"`` options apply spin-free exact-two-component (X2C) scalar-relativistic corrections using the exact-decoupling formulation :cite:`Kutzelnigg2005,Liu2009X2C`.
The spin-free X2C treatment constructs the modified Dirac Hamiltonian from the :term:`AO` overlap, kinetic, nuclear-attraction, and spin-free :math:`\boldsymbol{p}V\boldsymbol{p}` integrals, selects its electronic states, and projects their energies back into the original AO metric.

Both options use the one-electron (X2C-1e) approximation: only the one-electron Hamiltonian is modified, the two-electron integrals are unchanged, and spin-orbit coupling is not included.
ECPs and Cartesian atomic orbitals are not supported.
With ``relativity="sf-x2c"``, contracted basis functions are decontracted for the X2C transformation and the resulting one-electron Hamiltonian is then exactly recontracted.
Use ``relativity="sf-x2c-contracted"`` to perform the X2C transformation directly in the supplied contracted basis.

.. tab:: Python API

    .. literalinclude:: ../../../_static/examples/python/hamiltonian_constructor.py
         :language: python
         :start-after: # start-cell-x2c
         :end-before: # end-cell-x2c

.. tab:: C++ API

    .. literalinclude:: ../../../_static/examples/cpp/hamiltonian_constructor.cpp
         :language: cpp
         :start-after: // start-cell-x2c
         :end-before: // end-cell-x2c

QDK Cholesky
~~~~~~~~~~~~

.. rubric:: Factory name: ``"qdk_cholesky"``

A Cholesky decomposition-based implementation for Hamiltonian construction.
This method uses Cholesky decomposition of the electron repulsion integral (ERI) tensor to reduce memory requirements and computational cost while maintaining high accuracy.
The decomposition represents the four-center ERIs as products of three-center integrals (Cholesky vectors), which are transformed to the MO basis.
The output Hamiltonian stores the MO three-center integrals directly in a ``CholeskyHamiltonianContainer``, avoiding expansion to the full four-center representation.
Additionally, the original AO Cholesky vectors are preserved in the container when ``store_ao_cholesky_vectors`` is enabled, and can be retrieved via ``get_ao_cholesky_vectors()``.
Four-center integrals are lazily computed from the three-center integrals on demand.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Setting
     - Type
     - Description
   * - ``cholesky_tolerance``
     - float
     - Tolerance for Cholesky decomposition accuracy. Smaller values give higher accuracy but more Cholesky vectors. Values below the round-off level :math:`\sqrt{N(N+1)/2}\,\varepsilon\,\max(1, D_\mathrm{max})`, where :math:`N` is the number of atomic orbitals and :math:`D_\mathrm{max}` the largest ERI diagonal, are raised to it with a warning. Exact residual diagonals are nonnegative, so during the decomposition the tolerance is also raised, with a warning, to the size of the most negative one, which measures the accumulated round-off and integral error. Default: 1e-8
   * - ``cholesky_span_factor``
     - float
     - Only ERI diagonals of at least this fraction of the largest remaining diagonal are used as pivots; smaller ones are deferred until the largest has decreased. This bounds round-off amplification when many pivots are processed together. 0 disables the restriction. Default: 1e-2
   * - ``eri_threshold``
     - float
     - ERI screening threshold for skipping negligible shell quartets during Cholesky decomposition. Default: 1e-12
   * - ``store_ao_cholesky_vectors``
     - bool
     - Whether to store the AO three-center integrals in a ``CholeskyHamiltonianContainer`` in addition to the MO three-center integrals, which are always saved. Default: false
   * - ``cholesky_gemm_batch_cols``
     - int
     - Target number of ERI columns that are computed and orthogonalized together in one batch of the decomposition. Larger batches use larger matrix multiplications and more memory. Default: 20
   * - ``relativity``
     - string
     - Relativistic treatment (``""``, ``"sf-x2c"``, or ``"sf-x2c-contracted"``). Default: ``""`` (nonrelativistic)

Related classes
---------------

- :doc:`Orbitals <../data/orbitals>`: Input orbitals for Hamiltonian construction
- :doc:`Hamiltonian <../data/hamiltonian>`: Output Hamiltonian representation

Further reading
---------------

- The above examples can be downloaded as complete `Python <../../../_static/examples/python/hamiltonian_constructor.py>`_ or `C++ <../../../_static/examples/cpp/hamiltonian_constructor.cpp>`_ scripts.
- :doc:`ActiveSpaceSelector <active_space>`: Provides active orbital indices
- :doc:`MCCalculator <mc_calculator>`: Uses the Hamiltonian for correlation calculations
- :doc:`Settings <settings>`: Configuration settings for algorithms
- :doc:`Factory Pattern <factory_pattern>`: Understanding algorithm creation
