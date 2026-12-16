Hamiltonian Unitary Builder
===========================

The :class:`~qdk_chemistry.algorithms.HamiltonianUnitaryBuilder` algorithm in QDK/Chemistry constructs a unitary based on the Hamiltonian, such as time simulation unitary :math:`U(t) = e^{-iHt}` or block-encoded unitary :math:`U = \frac{H}{\|H\|}`.
Following QDK/Chemistry's :doc:`algorithm design principles <../design/index>`, it takes a :class:`~qdk_chemistry.data.HamiltonianDescription` (for example a :class:`~qdk_chemistry.data.QubitOperator` or a :class:`~qdk_chemistry.data.ModelHamiltonianDescription`) and produces a :class:`~qdk_chemistry.data.UnitaryRepresentation` as output.

Overview
--------

Building unitary from Hamiltonian — such as the Hamiltonian simulation unitary :math:`U(t) = e^{-iHt}` or block encoding unitary :math:`U = \frac{H}{\|H\|}` — is a central subroutine in many quantum algorithms.
The :class:`~qdk_chemistry.algorithms.HamiltonianUnitaryBuilder` provides a unified interface for methods that construct this operator from a :class:`~qdk_chemistry.data.HamiltonianDescription`.

QDK/Chemistry currently provides two families of implementations for this task: product formulas and block encoding.
The product formulas are:

- **Trotter-Suzuki** — deterministic product formulas that apply every Hamiltonian term in a fixed, repeated sequence, with controllable error via the Trotter order and number of time divisions :cite:`Suzuki1992`.
- **Zassenhaus** — deterministic product formulas that add explicit factors for recursively generated commutator corrections.
- **Hubbard plaquette** — a Trotterization specialized to the two-dimensional Fermi-Hubbard model.
- **qDRIFT** — randomized product formulas that sample terms with probability proportional to their coefficient magnitude, trading the fixed term ordering for a gate cost that depends on the Hamiltonian 1-norm rather than the number of terms :cite:`Campbell2019`.
- **Partially randomized** — a hybrid that treats the largest-weight terms deterministically with Trotter and the remaining long tail with qDRIFT-style sampling :cite:`Guenther2025`.

The resulting :class:`~qdk_chemistry.data.UnitaryRepresentation` objects wrap a ``PauliProductFormulaContainer`` (Trotter-Suzuki, Zassenhaus, qDRIFT, and partially randomized), a ``HubbardPlaquetteContainer`` (plaquette Trotterization, by default), or a block-encoding container (``LCUContainer``, ``LCUWalkContainer`` for the LCU quantum walk, or ``SOSSABlockEncodingContainer``).


Using the HamiltonianUnitaryBuilder
------------------------------------

.. note::
   This algorithm is currently available only in the Python API.

This section demonstrates how to create, configure, and run a Hamiltonian unitary builder.
The ``run`` method returns a :class:`~qdk_chemistry.data.UnitaryRepresentation` object that can be used by any algorithm that requires a Hamiltonian simulation unitary (e.g., :doc:`PhaseEstimation <phase_estimation>`).

Input requirements
~~~~~~~~~~~~~~~~~~

The :class:`~qdk_chemistry.algorithms.HamiltonianUnitaryBuilder` requires the following inputs:

HamiltonianDescription
   A :class:`~qdk_chemistry.data.HamiltonianDescription`, such as a :class:`~qdk_chemistry.data.QubitOperator` containing the Pauli-string representation of the Hamiltonian or a :class:`~qdk_chemistry.data.ModelHamiltonianDescription` like :class:`~qdk_chemistry.data.FermiHubbardModelHamiltonianDescription` holding a lattice and the model parameters.
   A :class:`~qdk_chemistry.data.QubitOperator` can be obtained from the :doc:`QubitMapper <qubit_mapper>` algorithm, constructed from a :doc:`model Hamiltonian <../model_hamiltonians>`, or built directly.
   The ``hubbard_plaquette`` builder takes a :class:`~qdk_chemistry.data.FermiHubbardModelHamiltonianDescription`.

.. rubric:: Creating a builder

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-create
      :end-before: # end-cell-create

.. rubric:: Configuring settings

Settings vary by implementation.
See `Available implementations`_ below for implementation-specific options.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-configure-trotter
      :end-before: # end-cell-configure-trotter

.. rubric:: Running the builder

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-run
      :end-before: # end-cell-run

Available implementations
-------------------------

QDK/Chemistry's :class:`~qdk_chemistry.algorithms.HamiltonianUnitaryBuilder` provides a unified interface for Hamiltonian simulation methods.
You can discover available implementations programmatically:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-list-implementations
      :end-before: # end-cell-list-implementations

.. _trotter-builder:

Trotter-Suzuki product formulas
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. rubric:: Factory name: ``"trotter"``

The Trotter-Suzuki decomposition approximates the time-evolution operator as a product of individual Pauli exponentials.
For a Hamiltonian :math:`H = \sum_j \alpha_j P_j`:

**First-order Trotter** (:math:`p = 1`):

.. math::

   e^{-iHt} \approx \left[\prod_j e^{-i\alpha_j P_j t / N}\right]^N

**Second-order Trotter** (Strang splitting, :math:`p = 2`):

.. math::

   e^{-iHt} \approx \left[\prod_{j=1}^{L-1} e^{-i\alpha_j P_j t / 2N} \cdot e^{-i\alpha_L P_L t / N} \cdot \prod_{j=L-1}^{1} e^{-i\alpha_j P_j t / 2N}\right]^N

**Higher even orders** are constructed via the recursive Suzuki composition :cite:`Suzuki1992`:

.. math::

   S_{2k}(t) = S_{2k-2}(u_k t)^2 \, S_{2k-2}\!\bigl((1-4u_k) t\bigr) \, S_{2k-2}(u_k t)^2

where :math:`u_k = 1/(4 - 4^{1/(2k-1)})`.

The number of Trotter steps :math:`N` can be specified directly (``num_divisions``) or computed automatically from a ``target_accuracy`` using one of two error bounds:

Commutator bound (default)
   A tighter bound :cite:`Childs2021` based on nested commutators:
   :math:`N = \lceil \frac{t^{2}}{2\epsilon} \sum_{j<k}\lVert[\alpha_jP_j,\alpha_kP_k]\rVert \rceil`

Naive bound
   A looser triangle-inequality bound:
   :math:`N = \lceil (\sum_j|\alpha_j|)^{2}t^{2}/\epsilon \rceil`

When both ``num_divisions`` and ``target_accuracy`` are specified, the builder uses whichever requires more Trotter steps.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``order``
     - int
     - Trotter-Suzuki order (1 for first-order, 2+ for higher even orders). Default is 1.
   * - ``minimize_pauli_exponentials``
     - bool
     - Reorder groups to minimize the number of Pauli exponentials for a fixed partition and even Suzuki order. Default is ``False``; first-order ordering is unchanged.
   * - ``target_accuracy``
     - float
     - Target approximation error :math:`\epsilon`. When set to 0.0 (default), automatic step-count estimation is disabled.
   * - ``num_divisions``
     - int
     - Explicit number of Trotter steps :math:`N`. When set to 0 (default), determined from ``target_accuracy``.
   * - ``error_bound``
     - str
     - Error bound strategy: ``"commutator"`` (default, tighter) or ``"naive"`` (simpler).
   * - ``weight_threshold``
     - float
     - Coefficient threshold below which Pauli terms are discarded. Default is 1e-12.
   * - ``fuse_group_boundaries``
     - bool
     - Fuse matching commuting-group boundaries without unrolling repetitions. Default is ``False``; independent of ``minimize_pauli_exponentials``.

.. _qdrift-builder:

qDRIFT randomized product formula
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. rubric:: Factory name: ``"qdrift"``

The qDRIFT method replaces the fixed term ordering of Trotter-Suzuki with *randomized sampling* :cite:`Campbell2019`.
Instead of applying every term once per step, it draws each elementary exponential independently from a probability distribution weighted by coefficient magnitude.
For a Hamiltonian :math:`H = \sum_j h_j P_j` with 1-norm :math:`\lambda = \sum_j |h_j|`:

#. Form the distribution :math:`p_j = |h_j| / \lambda`.
#. Draw :math:`N` terms independently according to :math:`p_j`.
#. Apply each sampled term at a *fixed* angle that depends only on :math:`\lambda`, :math:`t`, and :math:`N`:

.. math::

   U(t) \approx \prod_{k=1}^{N} e^{-i\,\mathrm{sign}(h_{j_k})\,\frac{\lambda t}{N}\,P_{j_k}}

The per-term angle :math:`\lambda t / N` is independent of the individual coefficient :math:`h_j`, so the gate cost depends on the 1-norm :math:`\lambda` and the target accuracy rather than on the number of terms :math:`L`.
This makes qDRIFT attractive for Hamiltonians with many small terms.

The approximation error (in expectation over the randomness) is bounded by :cite:`Campbell2019`

.. math::

   \epsilon \leq \frac{2 \lambda^2 t^2}{N}.

The number of samples :math:`N` can be set directly (``num_samples``) or computed automatically from a ``target_accuracy`` :math:`\epsilon` by inverting the bound, :math:`N = \lceil 2\lambda^2 t^2 / \epsilon \rceil`.
When both are provided, the larger of the two values is used, so ``num_samples`` acts as a floor.

Consecutive sampled terms that are identical and lie within a mutually commuting run can be fused via ``merge_duplicate_terms`` to reduce circuit depth; the merge is exact and preserves the error bound.
The ``commutation_type`` setting controls how commuting runs are detected: ``"qubit_wise"`` is stricter but always safe, while ``"general"`` (default) admits larger merge groups.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``num_samples``
     - int
     - Number of random samples :math:`N`. Acts as a floor when ``target_accuracy`` is set. Default is 100.
   * - ``target_accuracy``
     - float
     - Target approximation error :math:`\epsilon`. When set to 0.0 (default), automatic sample-count estimation is disabled.
   * - ``error_bound``
     - str
     - Strategy for the qDRIFT error bound. Currently only ``"campbell"`` (default) is supported.
   * - ``weight_threshold``
     - float
     - Coefficient threshold below which Pauli terms are discarded. Default is 1e-12.
   * - ``seed``
     - int
     - Random seed for reproducibility. Use -1 (default) for non-deterministic sampling.
   * - ``merge_duplicate_terms``
     - bool
     - Fuse identical Pauli terms within consecutive commuting runs to reduce circuit depth. Default is True.
   * - ``commutation_type``
     - str
     - Commutation check used when merging: ``"qubit_wise"`` (stricter) or ``"general"`` (default).

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-configure-qdrift
      :end-before: # end-cell-configure-qdrift

.. _partially-randomized-builder:

Partially randomized product formula
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. rubric:: Factory name: ``"partially_randomized"``

The partially randomized method is a hybrid that combines deterministic Trotter with randomized qDRIFT sampling :cite:`Guenther2025`.
It splits the Hamiltonian into a deterministic part and a random part:

.. math::

   H = H_D + H_R,

where :math:`H_D` collects the largest-weight terms (treated with a first- or second-order Trotter formula) and :math:`H_R` collects the remaining long tail of small terms (treated with qDRIFT-style sampling).
This is effective for chemistry Hamiltonians where a few terms dominate the weight while many small terms form a long tail: the dominant terms get the better :math:`\epsilon`-scaling of Trotter, while the tail gets the depth savings of randomization.

Each step applies :math:`H_D` and sandwiches a freshly sampled :math:`H_R` block inside it.
For a second-order (symmetric) Trotter formula the deterministic part is applied with half-angles in a palindromic sweep around the random block; the first-order variant applies :math:`H_D` at full angle followed by :math:`H_R`.

The split point is controlled by ``weight_threshold``: terms with :math:`|h_j|` at or above the threshold go into :math:`H_D`.
Setting it to ``-1.0`` selects the split automatically (top 10% of terms by weight, or a cost-optimal raw-rotation split when ``target_accuracy`` is set).
The accuracy-aware objective evaluates the implemented pre-merge count for every split, including integer sample sizing, the ``num_random_samples`` floor, and the all-random single-step case.
It does not predict duplicate-term merging because that reduction depends on the random draw and commutation pattern.

When ``target_accuracy`` :math:`\epsilon` is set, the builder becomes accuracy-aware.
The deterministic and random error budgets add to this target.
With :math:`s` given by ``accuracy_split``, the builder normalizes their relative square-root weights:

.. math::

  \begin{aligned}
  \epsilon_D &= \epsilon\,\frac{\sqrt{s}}{\sqrt{s}+\sqrt{1-s}}, \\
  \epsilon_R &= \epsilon\,\frac{\sqrt{1-s}}{\sqrt{s}+\sqrt{1-s}}.
  \end{aligned}

Thus :math:`\epsilon_D+\epsilon_R=\epsilon`, including for standalone use outside phase estimation.

.. note::

  This allocation is an implementation policy of the builder.
  The two evolution error budgets are combined additively, rather than using the phase-estimation variance and deterministic energy-bias quadrature rule in :cite:`Guenther2025`.
  Automatic deterministic step sizing retains its full-Hamiltonian heuristic, so budget normalization alone does not prove a bound for every Hamiltonian grouping.

The evolution is divided into :math:`r` outer Trotter steps sized from :math:`\epsilon_D` (using ``trotter_error_bound``), and the per-step qDRIFT sample count is sized from :math:`\epsilon_R` (Campbell bound).
Each of the :math:`r` steps draws a *fresh* independent qDRIFT block, which is required for the randomized error to add up correctly across steps.
With ``target_accuracy = 0.0`` (the default) a single step is used with ``num_random_samples`` samples, preserving the legacy behavior.

The Campbell bound sizes the tail for a diamond-norm tolerance, so it is conservative when the circuit is only read through a Hadamard test.
Bounding the draw-averaged signal instead requires :math:`\lambda_R^2 t^2 / (2\epsilon_R)` sampled rotations in total across all :math:`r` steps, a factor of four fewer.

The randomized part contributes :math:`O(\lambda_R^2 / \epsilon^2)` Pauli rotations, where :math:`\lambda_R = \sum_m |h_m|` is the 1-norm of :math:`H_R` :cite:`Guenther2025`.
Because the deterministic part removes the dominant terms from :math:`\lambda_R`, this is typically much smaller than the cost of applying qDRIFT to the full Hamiltonian.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``weight_threshold``
     - float
     - Terms with :math:`|h_j|` at or above this value are treated deterministically. Use -1.0 (default) for automatic selection.
   * - ``trotter_order``
     - int
     - Order of the Trotter formula for the deterministic part (1 or 2). Default is 2.
   * - ``num_random_samples``
     - int
     - Number of qDRIFT samples for :math:`H_R`. Acts as a per-step floor when ``target_accuracy`` is set. Default is 100.
   * - ``target_accuracy``
     - float
     - Target approximation error :math:`\epsilon`. When set to 0.0 (default), automatic parameterization is disabled.
   * - ``accuracy_split``
     - float
     - Relative weight :math:`s` for the normalized square-root allocation of the additive error budgets. Clamped to (0, 1). Default is 0.5.
   * - ``trotter_error_bound``
     - str
     - Error bound for sizing the outer Trotter step count: ``"commutator"`` (default, tighter) or ``"naive"``.
   * - ``seed``
     - int
     - Random seed for reproducibility. Use -1 (default) for non-deterministic sampling.
   * - ``tolerance``
     - float
     - Coefficient threshold below which Pauli terms are discarded. Default is 1e-12.
   * - ``merge_duplicate_terms``
     - bool
     - Fuse matching Pauli rotations within commuting runs, including deterministic rotations across step boundaries even when there is no random tail. Default is True.
   * - ``commutation_type``
     - str
     - Commutation check used when merging: ``"qubit_wise"`` (stricter) or ``"general"`` (default).

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-configure-pr
      :end-before: # end-cell-configure-pr


.. _zassenhaus-builder:

Zassenhaus product formulas
~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. rubric:: Factory name: ``"zassenhaus"``

The Zassenhaus decomposition approximates the time-evolution operator by recursively generating commutator correction terms.
For a Hamiltonian :math:`H = \sum_j \alpha_j P_j`, the first-order approximation is the Trotter product, and higher-order approximations introduce explicit product-formula factors for lower-order commutator corrections:

**First-order Zassenhaus** (:math:`p = 1`):
Matches the first-order Trotter product formula.

**Second-order Zassenhaus** (:math:`p = 2`):

.. math::

   e^{-iHt} \approx \left[ \prod_{j > k} e^{-\frac{1}{2} [H_j, H_k] t^2} \cdot \prod_j e^{-i H_j t} \right]^N

**Higher orders** (up to :math:`p = 4`) recursively construct explicit nested-commutator terms. Unlike Trotter-Suzuki formulas where step count is used to reduce commutator errors, the Zassenhaus builder computes low-order corrections explicitly.

The number of divisions can be specified directly (``num_divisions``) or computed automatically from a ``target_accuracy`` using one of two bounds:

Commutator bound (default)
   A tighter bound based on nested commutators of the first omitted exponent:
   :math:`N = \lceil \frac{\|C_{p+1}(-iH_1, \dots, -iH_m)\|^{1/p} t^{1+1/p}}{\epsilon^{1/p}} \rceil`

Naive bound
   A looser bound using the absolute coefficient sum of the first omitted exponent and the 1-norm of the Hamiltonian:
   :math:`N = \lceil \frac{(\kappa_{p+1} 2^p \|H\|_1^{p+1})^{1/p} t^{1+1/p}}{\epsilon^{1/p}} \rceil`

When ``order`` is set to ``0`` (auto), the builder dynamically sweeps orders 2, 3, and 4 to select the order that minimizes the total gate count (product of step reps and step terms) for the target accuracy.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``order``
     - int
     - Zassenhaus order (0 for auto, or 1 to 4). Default is 0.
   * - ``target_accuracy``
     - float
     - Target approximation error :math:`\epsilon`. When set to 0.0 (default), automatic step-count estimation is disabled.
   * - ``num_divisions``
     - int
     - Explicit number of Zassenhaus steps :math:`N`. When set to 0 (default), determined from ``target_accuracy``.
   * - ``error_bound``
     - str
     - Error bound strategy: ``"commutator"`` (default, tighter) or ``"naive"`` (simpler).
   * - ``weight_threshold``
     - float
     - Coefficient threshold below which Pauli terms are discarded. Default is 1e-12.

.. _hubbard-plaquette-builder:

Hubbard plaquette Trotterization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. rubric:: Factory name: ``"hubbard_plaquette"``

The plaquette builder Trotterizes the Fermi-Hubbard model with uniform hopping :math:`t` and on-site interaction :math:`U` on a two-dimensional square lattice, two spin orbitals per site.
Unlike the other builders, it takes a :class:`~qdk_chemistry.data.FermiHubbardModelHamiltonianDescription` rather than a :class:`~qdk_chemistry.data.QubitOperator`, and builds the Hamiltonian from its lattice and its parameters ``t``, ``u`` and ``epsilon``.
The lattice has to be periodic in both directions, with both sides even and at least four, or 2x2, because only then do the two plaquette tilings cover every bond exactly once.
Its geometry has to be the one :meth:`LatticeGeometry.square(width, height, periodic_x=True, periodic_y=True) <qdk_chemistry.data.LatticeGeometry.square>` builds: unit-spaced sites numbered ``y * width + x``, with period vectors ``(width, 0)`` and ``(0, height)``.
A translated, scaled, rotated or renumbered square lattice is rejected.

The hopping term splits into two layers of disjoint four-site plaquettes, :math:`P` and :math:`G`, each of which is evolved exactly :cite:`Campbell2022`.
The interaction is taken in its particle-hole symmetric form :math:`U \sum_i (n_{i\uparrow} - 1/2)(n_{i\downarrow} - 1/2)`, whose Jordan-Wigner image is pure :math:`ZZ`.
Each second-order step is the symmetric product :math:`P^{1/2} I^{1/2} G I^{1/2} P^{1/2}`, the "PIG" ordering of :cite:`Apel2026`.
The half-angle pink layers of neighbouring steps merge into one full-angle layer, so a repeated evolution emits a single half-angle pink layer only at each end.
The modes are likewise routed into pink order once at each end, so every pink plaquette stays local and only the gold layers route.
Setting ``num_electrons`` records the scalar offset to the described model, with its on-site energy :math:`\epsilon` and interaction :math:`U \sum_i n_{i\uparrow} n_{i\downarrow}`, so that phase estimation reports that model's energy.

By default the output is a ``HubbardPlaquetteContainer`` that stores the angles and step count rather than individual Pauli terms.
It is consumed by the :ref:`"hubbard_plaquette" controlled circuit mapper <hubbard-plaquette-mapper>`, :class:`~qdk_chemistry.algorithms.controlled_circuit_mapper.ControlledHubbardPlaquetteMapper`.

Setting ``container_type`` to ``"pauli_product_formula"`` instead emits every fermionic swap, Fourier butterfly and phase as a Pauli exponential, for the ``"pauli_sequence"`` and :ref:`"cswap_pauli_sequence" <cswap-pauli-sequence-mapper>` mappers.
The ``num_electrons`` shift then becomes an identity term in the circuit, so the phase-estimation window must cover the described model's energy rather than the particle-hole symmetric one.
Prefer ``"cswap_pauli_sequence"``, which applies the formula uncontrolled; ``"pauli_sequence"`` controls every swap and butterfly rotation as well, so it is costlier and mainly useful for compatibility.

The number of steps can be set directly (``num_divisions``) or estimated from ``target_accuracy`` with Campbell's error constant for the related IPG ordering :cite:`Campbell2022`.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``order``
     - int
     - Trotter order. Only 2 is supported. Default is 2.
   * - ``num_electrons``
     - int
     - Electron count for the scalar shift to the estimated energy. When set to -1 (default), the particle-hole symmetric model's energy is reported.
   * - ``target_accuracy``
     - float
     - Energy error budget that sizes the automatic step count. When set to 0.0 (default), automatic step-count estimation is disabled.
   * - ``num_divisions``
     - int
     - Explicit number of plaquette Trotter steps. When set to 0 (default), determined from ``target_accuracy``; otherwise the larger of the two is used.
   * - ``container_type``
     - str
     - Output container: ``"hubbard_plaquette"`` (default) or ``"pauli_product_formula"``.


Consuming term partitions
-------------------------

When the input :class:`~qdk_chemistry.data.QubitOperator` carries a populated :attr:`~qdk_chemistry.data.QubitOperator.term_partition`, the Trotter builder consumes it directly:

* :class:`~qdk_chemistry.data.LayeredPartition` (group → layer → index) is used as-is — the outer level controls the Strang/Suzuki splitting and each inner layer becomes one parallelisable sub-step.
* :class:`~qdk_chemistry.data.FlatPartition` (group → index) supplies commuting groups, but does not certify disjoint qubit supports.

The emitted formula retains each nonempty :class:`~qdk_chemistry.data.LayeredPartition` layer in ``layer_offsets``, after coefficient filtering and for every Suzuki schedule occurrence.
The :class:`~qdk_chemistry.algorithms.controlled_circuit_mapper.ControlledPauliSequenceMapper` uses these declared boundaries directly; no downstream regrouping is performed.
Layer propagation is independent of ``minimize_pauli_exponentials`` and ``fuse_group_boundaries``.

By default, groups are sorted by ascending layer count, preserving the historical splitting order.
This ordering does not generally minimize the number of individual Pauli exponentials.

Set ``minimize_pauli_exponentials=True`` on the ``"trotter"`` algorithm to place the group with the most active terms centrally and the second-largest group outside the Strang/Suzuki splitting.
Group sizes are counted after ``weight_threshold`` filtering, rather than by their number of disjoint layers.
Groups are moved only when this strictly lowers the structural count below; otherwise, including ties, the declared order and its Trotter error are kept.
Other groups retain their relative order, and ties between group sizes are resolved stably from the existing order.
Neither the input partition nor the layers within its groups are mutated.

For order :math:`2k`, let :math:`f=5^{k-1}`, :math:`M` be the number of active terms, and :math:`a,c` the sizes of the outer and central groups.
The internally fused one-step schedule contains :math:`2fM-(f-1)a-fc` individual Pauli exponentials.
Thus the selected endpoints minimize this structural count over permutations of the given partition.
The setting does not add fusion across symbolic repetitions, change the requested time or number of steps, or optimize angle-dependent gate synthesis.
Reordering can change Trotter error, so a lower count at fixed step size is not an equal-accuracy guarantee.
First-order formulas retain the default ordering even when the setting is enabled.

This is an algorithm :class:`~qdk_chemistry.data.Settings` option: it can be supplied to :func:`~qdk_chemistry.algorithms.create`, updated through ``settings()``, or passed in a nested :class:`~qdk_chemistry.data.AlgorithmRef` used by evolution or QPE builders.

Independently, ``fuse_group_boundaries=True`` retains ``group_offsets`` after ordering and ``weight_threshold`` filtering, with each group spanning all its layers, and calls :meth:`~qdk_chemistry.data.PauliProductFormulaContainer.fuse_boundaries` with ``atol=0.0``.
This preserves group order, requested time, and the Trotter approximation apart from floating-point rounding; see :ref:`compact-product-formulas` and :ref:`mapper compatibility <compact-formula-mappers>`.
Fusion trades storage for executed rotations: the rewritten formula stores the interior of the step twice, roughly doubling :attr:`~qdk_chemistry.data.PauliProductFormulaContainer.num_stored_terms`, while saving about one boundary group per repetition in :attr:`~qdk_chemistry.data.PauliProductFormulaContainer.num_pauli_exponentials`.
The relative saving is small when the boundary group is small compared with the step, as in higher-order Suzuki steps whose internal boundaries are already merged.

When ``term_partition is None`` each Pauli term is exponentiated as its own group.
Pre-populate the partition using the :ref:`term_grouper algorithm <algorithms-term-grouper>` or one of the :ref:`spin model Hamiltonian builders <model-term-partition>` to enable group-aware scheduling.

For lattice models, the edge coloring stored on :class:`~qdk_chemistry.data.LatticeGraph` feeds directly into the partition: edges of the same color have disjoint qubit supports and form a single parallelisable layer.
The :ref:`model Hamiltonian builders <model-term-partition>` consume this coloring automatically, so no manual geometry handling is required.

Example::

    from qdk_chemistry.data import LatticeGraph
    from qdk_chemistry.utils.model_hamiltonians import create_ising_hamiltonian
    from qdk_chemistry.algorithms import registry

    # 4-site open Ising chain: H = Σ Z_i Z_{i+1} + 0.5 Σ X_i
    graph = LatticeGraph.chain(4, periodic=False)
    hamiltonian = create_ising_hamiltonian(graph, j=1.0, h=0.5)

    # The edge coloring partitions ZZ terms into two layers by color:
    #   group 0 (field):  1 layer  → [X₀, X₁, X₂, X₃]
    #   group 1 (ZZ):     2 layers → [{Z₀Z₁, Z₂Z₃}, {Z₁Z₂}]
    print(hamiltonian.term_partition)
    # LayeredPartition(strategy='geometry_coloring', num_groups=2)

    # Second-order Trotter with 1 division produces the Strang splitting:
    #   S₂(t) = e^{fields·t/2}  e^{ZZ_layer0·t}  e^{ZZ_layer1·t}
    #           e^{fields·t/2}
    # where same-layer ZZ terms (e.g. Z₀Z₁ and Z₂Z₃) have disjoint
    # qubit support and are exponentiated independently within one step.
    trotter = registry.create("hamiltonian_unitary_builder", "trotter")
    trotter.settings().update({"order": 2, "num_divisions": 1, "time": 1.0})
    evolution = trotter.run(hamiltonian)
    container = evolution.get_container()

    # The grouped schedule uses 11 exponentiated terms per step,
    # vs. 13 for the ungrouped fallback — a 15% reduction that
    # compounds at higher Suzuki orders.
    print(f"{len(container.step_terms)} terms per Trotter step")
    for term in container.step_terms:
        label = ['I'] * 4
        for q, p in term.pauli_term.items():
            label[q] = p
        print(f"  exp(-i * {term.angle:+.4f} * {''.join(reversed(label))})")
    # Output:
    #   exp(-i * +0.2500 * IIIX)
    #   exp(-i * +0.2500 * IIXI)
    #   exp(-i * +0.2500 * IXII)
    #   exp(-i * +0.2500 * XIII)
    #   exp(-i * +1.0000 * IIZZ)
    #   exp(-i * +1.0000 * ZZII)
    #   exp(-i * +1.0000 * IZZI)
    #   exp(-i * +0.2500 * IIIX)
    #   exp(-i * +0.2500 * IIXI)
    #   exp(-i * +0.2500 * IXII)
    #   exp(-i * +0.2500 * XIII)


.. _compact-product-formulas:

Compact product-formula containers
----------------------------------

A :class:`~qdk_chemistry.data.PauliProductFormulaContainer` executes ``prefix_terms`` once, then ``step_terms`` repeated ``step_reps`` times, then ``suffix_terms`` once.
``step_terms`` is the repeated block: one product-formula step, or a rewritten block after boundary fusion.
:attr:`~qdk_chemistry.data.PauliProductFormulaContainer.num_pauli_exponentials` counts ``len(prefix_terms) + step_reps * len(step_terms) + len(suffix_terms)``; :attr:`~qdk_chemistry.data.PauliProductFormulaContainer.num_stored_terms` counts ``len(prefix_terms) + len(step_terms) + len(suffix_terms)``.
These are structural counts, not synthesized gate counts.

Optional ``group_offsets`` delimit validated commuting groups in ``step_terms`` only, increasing strictly from zero to the body length.
Without this metadata, boundary fusion treats each term as a singleton group.

Optional ``layer_offsets`` delimit validated disjoint-support layers over the stored concatenation ``prefix_terms + step_terms + suffix_terms``.
They increase strictly from zero to the stored term count and include both prefix/body and body/suffix boundaries; an empty formula uses ``(0,)``.
Fusion and composition retain the surviving terms' declared layers without merging neighboring layers; arbitrary body reordering falls back to singleton body layers.
Formulas without this metadata retain term-by-term controlled mapping.

:meth:`~qdk_chemistry.data.PauliProductFormulaContainer.fuse_boundaries` fuses repetition boundaries with equal commuting Pauli-word sets by adding signed angles, without unrolling.
A single commuting group absorbs the repetition count into its angles; formulas with nonempty ``prefix_terms`` or ``suffix_terms`` are returned unchanged, making the rewrite idempotent.
The finite, nonnegative ``atol`` (default ``1e-12``) drops only merged rotations with absolute angle at most that tolerance; unmatched small rotations remain.

:meth:`~qdk_chemistry.data.PauliProductFormulaContainer.combine` appends another formula's evolution, requiring the same register width and finite ``scale`` values with a finite sum.
It adds both formulas' ``scale`` values and uses compact fast paths for eligible identical bodies with matching layer schedules; otherwise the original flatten-and-adjacent-merge fallback expands both evolutions, including prefix and suffix terms, and returns ``step_reps=1``.

:doc:`JSON and HDF5 serialization <../data/serialization>` write schema ``0.3.0`` without expanding repetitions; convert ``0.2.0`` files from earlier releases with the :doc:`migration tool <../../migrating-data-files>`.
Plain formulas without prefix or suffix terms or group/layer metadata retain their legacy content hashes.
Compact storage and :ref:`mapping <compact-formula-mappers>` do not guarantee compact circuit export, simulation, or resource estimation.


.. _block-encoding-builder:

Block encoding
~~~~~~~~~~~~~~

Block encoding is a technique for embedding a non-unitary operator (such as :math:`H / \lambda`) into a larger unitary circuit.
Given an :math:`n`-qubit Hamiltonian :math:`H`, a block encoding uses :math:`a` ancilla qubits to construct a unitary :math:`U` such that:

.. math::

   (\langle 0|^{\otimes a} \otimes I)\, U\, (|0\rangle^{\otimes a} \otimes I) = \frac{H}{\lambda}

where :math:`\lambda \geq \|H\|` is a normalization factor (typically the L1 norm of the coefficients).
The Hamiltonian is encoded in the top-left block of the larger unitary — hence the name "block encoding."

Block encodings are the foundation for quantum algorithms such as qubitization, QSVT, and quantum linear system solvers.
QDK/Chemistry provides **LCU** (Linear Combination of Unitaries) block encoding
and **SOSSA** (sum-of-squares spectral amplification).

.. _lcu-builder:

LCU (Linear Combination of Unitaries)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. rubric:: Factory name: ``"lcu"``

The LCU builder constructs a block encoding of :math:`H / \lambda` using the PREPARE–SELECT pattern :cite:`Childs2012`.
For a Hamiltonian :math:`H = \sum_{j=1}^{L} \alpha_j P_j` with :math:`\lambda = \sum_j |\alpha_j|`:

**PREPARE oracle**

Prepares an ancilla register in the state :math:`|\psi\rangle = \sum_j \sqrt{|\alpha_j| / \lambda}\, |j\rangle` using :math:`\lceil \log_2 L \rceil` qubits.

**SELECT oracle**

Applies the corresponding Pauli string controlled on the ancilla index:

.. math::

   \text{SELECT} = \sum_{j=0}^{L-1} |j\rangle\langle j| \otimes P_j

with sign corrections absorbed into a phase vector.

**Block encoding circuit**

The composite circuit :math:`\text{PREP}^\dagger \cdot \text{SEL} \cdot \text{PREP}` realizes the block encoding:

.. math::

   (\langle 0| \otimes I)\, \text{PREP}^\dagger \cdot \text{SEL} \cdot \text{PREP}\, (|0\rangle \otimes I) = \frac{H}{\lambda}

**Quantum walk operator**

When ``quantum_walk=True``, the builder wraps the block encoding with a reflection to form the qubitization walk operator:

.. math::

   W = (2|0\rangle\langle 0| - I) \cdot \text{PREP}^\dagger \cdot \text{SEL} \cdot \text{PREP}

The walk operator has eigenvalues :math:`e^{\pm i \arccos(E_k/\lambda)}` where :math:`E_k` are the eigenvalues of :math:`H`.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``power``
     - int
     - The power to which the walk operator is raised. Default is 1.
   * - ``quantum_walk``
     - bool
     - If ``True``, wrap the block encoding with a reflection to form the qubitization walk operator. If ``False``, produce the plain block encoding. Default is ``False``.
   * - ``tolerance``
     - float
     - Minimum L1 norm below which the decomposition is considered ill-defined. Default is 1e-12.

.. rubric:: Example

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-run-lcu
      :end-before: # end-cell-run-lcu

The :class:`~qdk_chemistry.algorithms.circuit_mapper.psp_mapper.PSPMapper` defaults to
``dense_pure_state`` PREPARE and unary-iteration SELECT :cite:`Babbush2018`. To configure PREPARE,
for example alias sampling, which uses Toffolis but no rotations, pass an
:class:`~qdk_chemistry.data.AlgorithmRef`. For the available PREPARE methods, see
:doc:`StatePreparation <state_preparation>`:

.. tab:: Python API -- alias sampling PREPARE

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-lcu-prepare
      :end-before: # end-cell-lcu-prepare

The resulting :class:`~qdk_chemistry.data.UnitaryRepresentation` wraps an ``LCUContainer`` containing the Prepare and Select oracles.

Both uncontrolled and controlled ``prepare_select_prepare`` mappers accept
``select_method="unary_iteration"`` (default) or ``"multi_controlled"``.
The latter retains the SELECT construction prior to version 2.4.0.

Use ``dense_pure_state`` PREPARE for QIR export.

.. _qsvt-builder:

Quantum singular value transformation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. rubric:: Factory name: ``"qsvt"``

The :class:`~qdk_chemistry.algorithms.hamiltonian_unitary_builder.qsvt.QSVTBuilder` describes a
unitary whose *success block* applies a real polynomial to a normalized Hermitian operator.
It accepts a Pauli :class:`~qdk_chemistry.data.QubitOperator` and returns a
:class:`~qdk_chemistry.data.UnitaryRepresentation`. Set ``phases`` to a nonempty sequence
of native projector angles in radians, first applied first. Supply known angles directly,
or use :func:`~qdk_chemistry.algorithms.hamiltonian_unitary_builder.qsvt.phase_synthesis.synthesize_qsvt_phases`
with ascending, real, definite-parity Chebyshev coefficients for a polynomial bounded by one on
:math:`[-1,1]`. Building the unitary does not repeat phase synthesis.

``block_encoding_builder`` is an :class:`~qdk_chemistry.data.AlgorithmRef` to the
:ref:`plain Pauli LCU builder <lcu-builder>` (default ``lcu``, ``quantum_walk=False``, ``power=1``).
Walks, other encodings and non-unit powers are not interchangeable with this oracle.
The :class:`~qdk_chemistry.data.unitary_representation.containers.qsvt.QSVTContainer`
records :math:`\alpha=\sum_j |h_j|` over the retained Pauli terms as ``input_scale``.
The polynomial acts on :math:`H_{\rm retained}/\alpha`, not on energies in Hartree directly.
The full circuit is unitary; in general its success block is not, and there is no QPE energy decoder.

This example centers a filter at :math:`E_\star` by explicitly encoding :math:`H-E_\star I`.
Use the same energy convention for the center and the input operator, including any constant offset.
In the two-determinant subspace of the hydrogen molecule above, :math:`p(x)=1-x^2` passes
the central eigenstate with amplitude one. Its amplitude remains at least one half for
:math:`|E-E_\star|\leq\alpha/\sqrt{2}`. Dense diagonalization here is a small-system reference,
not an input to QSVT when the desired energy window is known.

.. tab:: Python API

  .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
    :language: python
    :start-after: # start-cell-qsvt-window
    :end-before: # end-cell-qsvt-window

.. _qsvt-circuit-mapper:

.. rubric:: Circuit mapper

Map the representation with ``create("circuit_mapper", "qsvt")``.
The :class:`~qdk_chemistry.algorithms.circuit_mapper.QSVTMapper` delegates the bare oracle to
``block_encoding_mapper``. Its default is ``prepare_select_prepare`` with dense PREPARE and
unary-iteration Pauli SELECT. For example, the following configuration uses QROM for PREPARE;
its table loader is owned by that oracle, not by QSVT:

.. code-block:: python

   from qdk_chemistry.algorithms import create
   from qdk_chemistry.data import AlgorithmRef

   mapper = create("circuit_mapper", "qsvt", block_encoding_mapper=AlgorithmRef(
       "circuit_mapper", "prepare_select_prepare",
       prepare=AlgorithmRef("state_prep", "qrom", rotation_bit_precision=8),
   ))

``alias_sampling`` and ``qrom`` support Q# simulation and estimation. At finite PREPARE precision
the filter acts on the block actually encoded; the phase plan's residual does not cover this error.
These PREPAREs inherit the inner mapper's QIR export limitation. Use the dense default for QIR or
serialization of the compiled :class:`~qdk_chemistry.data.Circuit`. The mathematical representation
can be serialized to JSON or HDF5 regardless of the PREPARE choice.

For :math:`d+1` angles, the coherent operation uses one extraction flag and makes :math:`d`
oracle queries, alternating forward and adjoint, beginning with forward. It does not measure the
success registers. The standalone circuit runs once on the zero input and returns measurements
of ``[system | block ancillas | flag]`` in register order. A shared phase gradient, if needed,
is prepared and restored once and is excluded from readout. Accept an output only when every
index in ``circuit.metadata.success_zero_qubits`` reads zero. Executor bitstrings place index zero
on the right. For trial state :math:`|\psi\rangle` and implemented success block :math:`K`, the
ideal probability is :math:`P=\|K|\psi\rangle\|^2`. Independent retries require :math:`1/P`
attempts on average if :math:`P>0`; this multiplies gate use and serial runtime, not peak qubits.
Account for trial-state preparation and readout on each attempt when estimating a workflow.

By default, the QSVT mapper leaves oracle queries uncached so the estimator traces their rotations
and scratch-qubit allocations in context. For faster standalone gate and measurement counts, set
``cache_oracle_estimates=True`` on the mapper. This reuses the cost of each oracle direction; it
does not reduce the number of queries the circuit executes. Use the default when you need rotation
depth or peak logical qubits: replaying a cached query does not reproduce its scheduling or scratch
allocations. The reusable Q# operation remains uncached in either mode.

.. tab:: Python API -- success probability and conditional overlap

   .. literalinclude:: ../../../_static/examples/python/hamiltonian_unitary_builder.py
      :language: python
      :start-after: # start-cell-qsvt-success
      :end-before: # end-cell-qsvt-success

.. _sossa-builder:

Sum-of-squares spectral amplification
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. rubric:: Factory name: ``"sossa"``

The SOSSA builder :cite:`Low2025` takes the structured operator produced by
the :ref:`sum-of-squares mapper <sum-of-squares-qubit-mapper>`.
It returns a
:class:`~qdk_chemistry.data.unitary_representation.containers.sossa.SOSSABlockEncodingContainer`
with numerical PREPARE/SELECT data and normalization :math:`\Lambda`.
The corresponding ``circuit_mapper`` / ``sossa`` emits

.. math::

   B = U^\dagger R_{\mathrm{inner}} U,\qquad
   W = R_{\mathrm{outer}} B.

The uncontrolled mapper returns :math:`B`, not the completed walk :math:`W`.
:ref:`Unary QPE <unary-qpe-algorithm>` supplies the outer reflections and
requires unit power. For native standard QPE, use the
:ref:`controlled SOSSA mapper <controlled-sossa-mapper>`.
Both paths require canonical blocked Jordan-Wigner ordering and untapered
input. Iterative SOSSA QPE is not supported.

For a completed-walk eigenphase :math:`\varphi`, the energy decoder is

.. math::

   E = E_{\mathrm{shift}} + 2\Lambda\cos^2(\pi\varphi).

This is a total energy, including the input Hamiltonian's core energy.
The normalization must be positive and finite. Individual zero-weight
generator rows remain valid when the total normalization is positive.

.. _sossa-query-guidance:

Reference energies and query precision
"""""""""""""""""""""""""""""""""""""""

The builder accepts either ``reference_ground_state_energy`` (a total
energy) or ``reference_energy_gap``:

.. math::

   E_{\mathrm{gap}} = E_{\mathrm{ref}} - E_{\mathrm{shift}},\qquad
   \lambda_{\mathrm{eff}}
   = \sqrt{E_{\mathrm{gap}}(2\Lambda-E_{\mathrm{gap}})}.

A supplied reference must satisfy :math:`0<E_{\mathrm{gap}}<2\Lambda`.
Without either reference, the block encoding can still be built, but
accessing ``lambda_eff`` for a query-count estimate raises an error.

The factor container's ``get_lambda()``, the mapped normalization
:math:`\Lambda`, and :math:`\lambda_{\mathrm{eff}}` are distinct quantities.
The last is the local magnitude of the energy derivative with respect to
the walk phase angle at the reference energy.
For the unary cosine-window convention, a query-count guide is

.. math::

   p_{\mathrm{guide}}
   = \left\lceil\frac{\pi s}{2\epsilon_{\mathrm{PEA}}}\right\rceil,
   \qquad
   s=\begin{cases}
       \lambda & \text{LCU},\\
       \lambda_{\mathrm{eff}} & \text{SOSSA near the reference}.
     \end{cases}

This uses a local sensitivity and the phase-estimation error convention of
the query schedule :cite:`Babbush2018,Lee2021`.
It is not a global, fixed-confidence energy-error guarantee.
Reference uncertainty, branch selection, trial-state overlap, sampling,
factorization, screening, coefficient rounding, and rotation synthesis
must be accounted for separately.
The unary phase-estimation caller sets a positive ``num_queries`` explicitly; it need not be a
power of two, and the library does not select it automatically.

See the `SOSSA resource-estimation notebook
<https://github.com/microsoft/qdk-chemistry/blob/main/examples/sossa_qre.ipynb>`_
for factorization, simulation, and resource estimation, or the
:ref:`compact resource-estimation example <release-v2.3.0>`.

Circuit precision and shared registers
""""""""""""""""""""""""""""""""""""""

.. _sossa-mapper-settings:

.. rubric:: SOSSA circuit mapper settings

Opt-in variants follow :cite:`Low2026,Shirobokov2026,Caesura2025`.
These settings apply to both ``circuit_mapper`` / ``sossa`` and
``controlled_circuit_mapper`` / ``sossa``.

Recommended workflow for choosing settings:

1. Start with the defaults for resource estimation (or ``"direct"`` inner PREPARE and SELECT for small-system statevector simulation).
2. Tune ``coefficient_bit_precision`` and ``rotation_bit_precision`` to the target discretization accuracy.
3. If qubit width is the bottleneck, increase ``max_givens_rotation_batches`` (and optionally cap ``max_swap_address_bits`` or switch ``lookup_method``).
4. Compare advanced variants (``"one_hot"``, ``"bell_parity"``, ``"dirty_select_swap"``, ``"skew_tree"``) with resource estimates for your Hamiltonian; none is an unconditional upgrade in both qubits and Toffolis.

Note that ``"one_hot"`` refers to two distinct mechanisms: in ``inner_prepare_algorithm`` it retains a decoded outer-index register across the block to avoid 2D QROAM lookups, whereas in ``select_algorithm`` it loads a one-hot register over distinct Givens angle vectors instead of binary angle words. Their qubit/Toffoli tradeoffs differ and they may be enabled independently.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Type
     - Description
   * - ``outer_prepare_algorithm``
     - :class:`~qdk_chemistry.data.AlgorithmRef`
     - Outer PREPARE implementation, configured independently of ``lookup_method``. Default: ``state_prep`` / ``alias_sampling``.
   * - ``inner_prepare_algorithm``
     - str
     - ``["controlled_alias_sampling", "one_hot", "direct"]``: 2D alias QROAM (default), decoded one-hot outer index (fewer Toffolis when outer dimension is modest, at extra ancilla width), or exact statevector simulation.
   * - ``select_algorithm``
     - str
     - ``["qrom_phase_gradient", "one_hot", "direct"]``: QROM-loaded angle words with phase-gradient adders (default), one-hot register over distinct angle vectors (can save Toffolis when distinct vectors are few, requires ``max_givens_rotation_batches=1``), or continuous controlled-``Ry`` rotations for simulation.
   * - ``spin_swap``
     - str
     - ``["controlled_swap", "bell_parity"]``: ``N`` controlled SWAPs (default) or Bell-basis singlet parity sharing the middle parity across ``Reflect`` (saves ``N - 2`` Toffolis per block at +1 parity ancilla).
   * - ``coefficient_bit_precision``
     - int
     - Alias-sampling coefficient precision, from 1 through 30. Default: 10.
   * - ``rotation_bit_precision``
     - int
     - For angle-word SELECT (``"qrom_phase_gradient"`` and ``"one_hot"``), sets both the angular grid (:math:`2\pi / 2^b`, stored in ``b - 1`` bits) and phase-gradient width, from 2 through 30. Does not quantize ``"direct"`` SELECT (which applies continuous rotations with no phase gradient and accepts 1 through 30). Outer QROM PREPARE must separately set a matching width. Default: 10.
   * - ``max_givens_rotation_batches``
     - int
     - Upper bound on Givens-angle streaming passes to trade extra lookups for fewer angle-register qubits. Dependencies: ``"qrom_phase_gradient"`` enforces ``1 <= max_givens_rotation_batches <= min(4096, N - 1)`` for ``N > 1``; ``"one_hot"`` requires ``1``; ``"direct"`` ignores it. Default: 1.
   * - ``lookup_method``
     - str
     - ``["select", "select_swap", "dirty_select_swap", "skew_tree"]``: plain unary iteration, clean QROAM (default), dirty QROAM borrowing idle system qubits, or box-restricted skew-tree lookup. Default: ``"select_swap"``.
   * - ``max_swap_address_bits``
     - int
     - Cap on a QROAM swap network's address width ``λ`` (``2^λ`` parallel copies, not total qubits): ``-1`` automatic, ``0`` no swaps, up to 30. Default: -1.

Angle-word SELECT always uses range-reduced words, controlled-adder Givens steps, and measurement-based lookup erasure.

``lookup_method`` scope by stage:

- **Resident** (``max_givens_rotation_batches=1``) and ``"one_hot"`` **SELECT** use no swap network; ``"skew_tree"`` replaces plain ``Select`` on those unswapped Givens loads, while ``"select_swap"`` and ``"dirty_select_swap"`` add no swaps there.
- **Streamed** ``"qrom_phase_gradient"`` **SELECT** (``max_givens_rotation_batches > 1``) and ``"controlled_alias_sampling"`` **inner PREPARE** can use clean (``"select_swap"``) or borrowed-qubit (``"dirty_select_swap"``) swap networks.
- ``"skew_tree"`` applies only to unswapped Givens-angle loads and retains clean select-swap fallbacks (for inner alias tables and whenever a clean swap network beats the skew tree on a streamed batch).
- **Outer PREPARE** is configured separately through ``outer_prepare_algorithm``.

``coefficient_bit_precision`` and ``rotation_bit_precision`` control
different approximations and do not define a total energy-error budget.
The mapper applies ``coefficient_bit_precision`` to both outer and inner
alias sampling. For an outer PREPARE exposing ``bits_precision`` or
``allocate_phase_gradient``, it sets those to its coefficient precision
and ``False``, respectively, overriding the nested values.
For outer QROM preparation, set its ``rotation_bit_precision`` to agree
with SELECT.

The mapped :class:`~qdk_chemistry.data.Circuit` declares its complete
argument width through ``num_qubits``.
Its ``num_phase_gradient_ancillas`` metadata identifies a caller-owned
suffix that must be initialized once and excluded from zero-state
reflections. Shared PREPARE and SELECT gradients must have identical
nonzero widths.
Internal lookup scratch is not part of the caller-visible register.

Related classes
---------------

- :class:`~qdk_chemistry.data.UnitaryRepresentation`: Output data class wrapping the product formula, plaquette, or block-encoding container
- :class:`~qdk_chemistry.data.HamiltonianDescription`: Input Hamiltonian, such as a :class:`~qdk_chemistry.data.QubitOperator` or a :class:`~qdk_chemistry.data.ModelHamiltonianDescription`
- :doc:`PhaseEstimation <phase_estimation>`: Consumer of the hamiltonian unitary

Further reading
---------------

- The above examples can be downloaded as a complete `Python <../../../_static/examples/python/hamiltonian_unitary_builder.py>`_ script.
- :doc:`PhaseEstimation <phase_estimation>`: Quantum phase estimation algorithms
- :doc:`QubitMapper <qubit_mapper>`: Map fermionic Hamiltonians to qubit operators
- :doc:`Settings <settings>`: Configuration settings for algorithms
- :doc:`Factory Pattern <factory_pattern>`: Understanding algorithm creation
