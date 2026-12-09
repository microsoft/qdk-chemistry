Effective Hamiltonian construction
==================================

The :class:`~qdk_chemistry.algorithms.EffectiveHamiltonianConstructor` algorithm in QDK/Chemistry defines a common interface for downfolding a Hamiltonian from a larger orbital window into a smaller target space.
Following QDK/Chemistry's :doc:`algorithm design principles <../design/index>`, it takes a reference :class:`~qdk_chemistry.data.Wavefunction`, an input :class:`~qdk_chemistry.data.Hamiltonian`, and target-space orbital indices as input and produces an effective :class:`~qdk_chemistry.data.Hamiltonian` as output.
The interface leaves the downfolding approximation and method-specific diagnostics to the concrete implementation.

Overview
--------

Let the orbital window :math:`W` be partitioned into a target space :math:`P` and an external space :math:`Q`:

.. math::

   W = P \cup Q,
   \qquad
   P \cap Q = \varnothing.

Using :math:`\hat P` and :math:`\hat Q` for the corresponding projectors, the full-window Hamiltonian has the block structure

.. math::

   H_W =
   \begin{pmatrix}
      H_{PP} & H_{PQ} \\
      H_{QP} & H_{QQ}
   \end{pmatrix},
   \qquad
   H_{PP} = \hat P H_W \hat P.

An implementation accounts for the influence of :math:`Q` while constructing an effective Hamiltonian that acts only in :math:`P`:

.. math::

   \mathcal{D}\!\left(\lvert \Psi_{\mathrm{ref}} \rangle, H_W, P\right)
   = H_{\mathrm{eff}}^{P},
   \qquad
   H_{\mathrm{eff}}^{P} = \hat P H_{\mathrm{eff}}^{P} \hat P,

where :math:`\mathcal{D}` denotes the selected downfolding implementation.
The interface does not prescribe how the coupling blocks :math:`H_{PQ}` and :math:`H_{QP}` or the external block :math:`H_{QQ}` contribute to :math:`H_{\mathrm{eff}}^{P}`.

Using the EffectiveHamiltonianConstructor
-----------------------------------------

The ``run`` method takes a reference wavefunction, a full-window Hamiltonian, and the target-space indices and returns the effective Hamiltonian acting in :math:`P`.

Input requirements
~~~~~~~~~~~~~~~~~~

The :class:`~qdk_chemistry.algorithms.EffectiveHamiltonianConstructor` requires the following inputs:

Reference wavefunction
   A :class:`~qdk_chemistry.data.Wavefunction` that defines the reference state used by the downfolding method.

Input Hamiltonian
   A :class:`~qdk_chemistry.data.Hamiltonian` expressed over the complete orbital window :math:`W`.

Target-space indices
   A :class:`~qdk_chemistry.data.symmetry.SymmetryBlockedIndexSet` containing the indices of :math:`P`.
   These are absolute molecular-orbital indices, drawn from the same index universe as ``Orbitals.active_indices()``, and must lie within the active space of :math:`W`.

Output contract
~~~~~~~~~~~~~~~

The returned :class:`~qdk_chemistry.data.Hamiltonian` is expressed over :math:`P` and satisfies:

- its orbitals have ``active_indices()`` equal to the requested target-space indices;
- its orbitals classify fully occupied orbitals of :math:`Q = W \setminus P` as inactive and unoccupied orbitals of :math:`Q` as virtual, while preserving the input Hamiltonian's inactive orbitals;
- its inactive Fock matrix, when present, is consistent with the output inactive orbitals and may therefore differ from the input Hamiltonian's inactive Fock matrix;
- the scalar shift from folding in :math:`Q` is added to the constant (zero-body) energy term, and the remaining :math:`Q` contribution is folded into the integrals.

The occupied/virtual partition of :math:`Q` is method dependent and is determined by the concrete implementation from its reference state.
Classifying an orbital of :math:`Q` as virtual describes its occupation in the output orbital metadata; it does not place that orbital in the effective active space.

The effective Hamiltonian already includes the contribution of :math:`Q` and exists only in the returned :class:`~qdk_chemistry.data.Hamiltonian`:

- Correlate only :math:`P` with it; a separate correlation treatment of :math:`Q`, such as an MP2 or coupled-cluster energy of the full window, counts the contribution of :math:`Q` twice.
- Its orbitals mark :math:`P` and the folded orbitals but do not encode the effective Hamiltonian.
  A :doc:`HamiltonianConstructor <hamiltonian_constructor>` run on them, or on orbitals that an :doc:`ActiveSpaceSelector <active_space>` derives from them, computes the bare Hamiltonian and discards the downfolding, so select :math:`P` before downfolding.
- Its eigenvectors are states of the downfolded problem in :math:`P`, not projections of the full-window states; their reduced density matrices, and quantities derived from them such as orbital entropies, generally differ from those of the full-window state.
- Its two-body integrals may have only 4-fold permutation symmetry, which consumers that require 8-fold symmetry, such as :term:`FCIDUMP` export, reject.

Input validation is opt-in.
The ``run`` method does not validate its arguments; each concrete implementation decides whether to check the space contract :math:`P \subseteq W_H` and :math:`W_{\mathrm{ref}} \subseteq W_H` before computing.

The base interface defines no common settings.
Concrete implementations can expose method-specific configuration through the ``settings()`` object.
See :doc:`Settings <settings>` for a general treatment of algorithm settings in QDK/Chemistry.

.. rubric:: Creating a constructor

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/effective_hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-create
      :end-before: # end-cell-create

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/effective_hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-create
      :end-before: // end-cell-create

.. rubric:: Configuring settings

Settings can be modified using the ``settings()`` object.
See `Available implementations`_ below for implementation-specific options.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/effective_hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-configure
      :end-before: # end-cell-configure

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/effective_hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-configure
      :end-before: // end-cell-configure

.. rubric:: Running the calculation

The example below prepares the inputs of the `QDK DUCC`_ implementation.
It obtains :math:`T_1` and :math:`T_2` amplitudes over the full window from a :class:`~qdk_chemistry.algorithms.DynamicalCorrelationCalculator`, selects :math:`P` with an :doc:`ActiveSpaceSelector <active_space>`, and diagonalizes the effective Hamiltonian in :math:`P` with a :doc:`MultiConfigurationCalculator <mc_calculator>`.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/effective_hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-run
      :end-before: # end-cell-run

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/effective_hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-run
      :end-before: // end-cell-run

Available implementations
-------------------------

You can discover available implementations programmatically:

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/effective_hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-list-implementations
      :end-before: # end-cell-list-implementations

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/effective_hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-list-implementations
      :end-before: // end-cell-list-implementations

QDK DUCC
~~~~~~~~

.. rubric:: Factory name: ``"qdk_ducc"`` (default)

The :class:`~qdk_chemistry.algorithms.QdkDuccConstructor` implements double unitary coupled-cluster (DUCC) downfolding :cite:`Bauman2019` using real singles and doubles amplitudes, :math:`T_1` and :math:`T_2`, without triples amplitudes.
Its input :class:`~qdk_chemistry.data.Wavefunction` must carry amplitudes over the same orbital window :math:`W` as the input :class:`~qdk_chemistry.data.Hamiltonian`, together with a single-determinant reference.
Store both singles and doubles; supply zero singles when the amplitude source contains only doubles.
Restricted closed-shell and unrestricted open-shell references are supported, including windows with frozen-core orbitals outside :math:`W`.
The alpha and beta channels must have equal orbital counts in both :math:`W` and the nonempty target :math:`P`, but their occupations and unrestricted orbital selections may differ.
Restricted amplitudes must obey the closed-shell spin relations; spatial doubles and their explicit same-spin antisymmetrizations are both accepted.
Unrestricted same-spin doubles may be stored as the full antisymmetric tensor or only for :math:`i<j` and :math:`a<b`.
The output preserves the input restrictedness.
Restricted two-electron integrals and unrestricted same-spin blocks satisfy :math:`(pq|rs)=(rs|pq)=(qp|sr)`, while the alpha-beta block satisfies only :math:`(pq|rs)=(qp|sr)`.
Unrestricted same-spin blocks store the antisymmetrized integrals :math:`\tfrac{1}{2}\left[(pq|rs)-(ps|rq)\right]`, which represent the same operator as plain integrals.

External amplitudes are those whose orbital indices are not entirely contained in :math:`P`.
The anti-Hermitian generator is

.. math::

   \sigma = T_{\mathrm{ext},1} + T_{\mathrm{ext},2}
            - \left(T_{\mathrm{ext},1} + T_{\mathrm{ext},2}\right)^\dagger.

Define :math:`C_0(A)=A` and :math:`C_{n+1}(A)=[C_n(A),\sigma]`.
For level :math:`1\leq L\leq 2`, the transformed operator is

.. math::

   \overline{H}^{(L)} = \sum_{n=0}^{L}\frac{C_n(H)}{n!}
                        + \frac{C_{L+1}(F)}{(L+1)!},

where :math:`F` is the reference Fock operator :cite:`Bauman2022`.
Intermediate commutators are not truncated by particle rank; only the final reference-normal-ordered scalar, one-body, and two-body terms are retained and downfolded into :math:`P`.
Level 0 performs bare downfolding without commutator corrections.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Setting
     - Type
     - Description
   * - ``level``
     - int
     - Commutator level, from 0 to 2 inclusive. Default: 2.

QDK DSRG-PT2
~~~~~~~~~~~~

.. rubric:: Factory name: ``"qdk_dsrg_pt2"``

The :class:`~qdk_chemistry.algorithms.QdkDsrgPT2Constructor` constructs the fixed-reference, second-order effective Hamiltonian of the driven similarity renormalization group (DSRG-PT2) :cite:`Evangelista2014,Li2015,Li2017`.
Both single- and multi-determinant reference states are supported via the multireference formulation (DSRG-MRPT2).

DSRG applies a continuous unitary transformation :math:`\bar H(s) = e^{-\hat A(s)} H_W e^{\hat A(s)}` with anti-Hermitian generator :math:`\hat A = \hat T - \hat T^\dagger` to suppress couplings between :math:`P` and :math:`Q` as a function of the flow parameter :math:`s`.
Through second order, the effective Hamiltonian :cite:`Li2017` is

.. math::

   H_{\mathrm{eff}}^{P} = \hat P\left(H_W + \tfrac{1}{2}\big[\tilde H, \hat A\big]\right)\hat P,

where :math:`\tilde H` is :math:`H_W` with renormalized couplings :cite:`Li2015,Li2017`.

The nonempty target space :math:`P` (the active orbitals) must contain every correlated or singly occupied orbital of the reference: every orbital in :math:`Q = W \setminus P` must be doubly occupied (core) or empty (virtual) in the reference, with spin 1-RDM occupations 1 or 0 and no coherence with other orbitals.
Reference core and virtual orbitals inside :math:`P` are embedded into the reference as doubly occupied and empty active orbitals.
The orbital energies :math:`\varepsilon_{p\sigma}` are the diagonal elements of the generalized Fock matrices

.. math::

   F^\sigma_{pq} = h^\sigma_{pq}
          + \sum_{\tau}\sum_{rs} \gamma^\tau_{rs}(pq|rs)^{\sigma\tau}
          - \sum_{rs} \gamma^\sigma_{rs}(pr|sq)^{\sigma\sigma}

in the semicanonical basis, which diagonalizes each :math:`F^\sigma` separately within the core, active, and virtual blocks.
Here :math:`\gamma^\sigma` is the reference 1-RDM of spin :math:`\sigma`: the reference's active 1-RDM in the active block and the identity on the core.
Blocks that are already diagonal to numerical tolerance (as for converged canonical Hartree-Fock orbitals) are left unrotated.

The first-order cluster operator :math:`\hat T` excites from core and active orbitals into active and virtual orbitals, excluding purely active excitations.
With the antisymmetrized integrals :math:`v^{ij}_{ab} = \langle ab \Vert ij \rangle` and the gaps :math:`\Delta^{ij}_{ab} = \varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b` in the semicanonical basis, its doubles amplitudes and the renormalized couplings are

.. math::

   t^{ij}_{ab} = v^{ij}_{ab}\,\frac{1 - e^{-s(\Delta^{ij}_{ab})^2}}{\Delta^{ij}_{ab}},
   \qquad
   \tilde v^{ij}_{ab} = v^{ij}_{ab}\left(1 + e^{-s(\Delta^{ij}_{ab})^2}\right),

where :math:`s` is the flow parameter.
Singles use the same Gaussian regularization with the standard :math:`t_2`-coupled driving term :cite:`Li2015`.

The commutator in :math:`H_{\mathrm{eff}}^{P}` keeps its scalar, one- and two-body parts in reference normal order :cite:`Kutzelnigg1997` through the two-body cumulant :math:`\lambda_2`, neglecting the three-body cumulant :math:`\lambda_3` and discarding the residual three-body operator.
In DSRG-MRPT2, :math:`\lambda_3` shifts only the scalar of :math:`H_{\mathrm{eff}}^{P}` and vanishes for single-determinant references, but the shift depends on the reference, so neglecting it roughly doubles the nonparallelity error of potential energy curves :cite:`Li2015`.
The result is returned in ordinary normal order over the unrotated orbitals of :math:`P`.
When :math:`P` matches the reference active space, the reference expectation value of :math:`H_{\mathrm{eff}}^{P}` is the unrelaxed DSRG-MRPT2 energy :cite:`Li2015`, and diagonalizing :math:`H_{\mathrm{eff}}^{P}` over :math:`P` gives the partially relaxed energy :cite:`Li2017,Li2018`, both without :math:`\lambda_3`.
When :math:`P` embeds extra orbitals beyond the reference active space, excitations within :math:`P` are left to the subsequent solve and the reference expectation value is not a standard DSRG-MRPT2 energy.

At finite :math:`s`, amplitudes vanish smoothly as the gap closes, and larger :math:`s` regularizes less.
For a closed-shell Hartree-Fock reference on canonical orbitals with :math:`P` containing only occupied orbitals, the reference expectation value is the Hartree-Fock energy plus regularized MP2 — each :math:`ij \to ab` term scaled by :math:`1 - e^{-2s(\Delta^{ij}_{ab})^2}` — recovering MP2 as :math:`s \to \infty`.
A warning is logged when any amplitude exceeds one.

The reference may be any real, self-dual :class:`~qdk_chemistry.data.Wavefunction` providing active 1- and 2-RDMs (such as a single determinant, a CAS-CI/ASCI state computed with ``calculate_one_rdm=True`` and ``calculate_two_rdm=True``, or an MPS with stored RDMs).
For restricted Hamiltonians, either spin-dependent or spin-traced active 1- and 2-RDMs are accepted; unrestricted Hamiltonians require spin-dependent active 1- and 2-RDMs.
The input Hamiltonian must be Hermitian (restricted or unrestricted), with inactive orbitals matching the reference core outside :math:`W`, and the :math:`\alpha` and :math:`\beta` channels must use the same orbital index sets for :math:`P`, :math:`W`, and the inactive spaces.
Its two-body integrals are read as stored and must have the Hermitian symmetries stated below for the output blocks.

The output preserves the reference orbital basis and the input spin restriction.
On restricted orbitals the reference densities, including :math:`\gamma^\sigma` above, are averaged over spin rotations before the cumulant is formed :cite:`Li2021`.
For an eigenstate of :math:`S^2` this is the equal-weight ensemble of its :math:`M_S` components, so the result is spin-free and the same for every component; for a singlet it is the state-specific operator.
On unrestricted orbitals the reference's own spin-resolved densities are used, and an open-shell reference gives a spin-dependent operator for its :math:`M_S` component.
Restricted and same-spin (``aaaa``, ``bbbb``) two-body blocks satisfy 4-fold (not 8-fold) symmetry, :math:`(pq|rs) = (qp|sr) = (rs|pq)`, while an unrestricted ``aabb`` block satisfies 2-fold Hermiticity, :math:`(pq|rs)^{\alpha\beta} = (qp|sr)^{\alpha\beta}`.

.. rubric:: Settings

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Setting
     - Type
     - Description
   * - ``flow_parameter``
     - float
     - Nonnegative flow parameter :math:`s`, in inverse squared energy units (:math:`E_h^{-2}` for molecules); ``0`` returns the bare operator over :math:`P`. Default: 0.5

.. rubric:: Example

With the inputs of the DUCC example above, DSRG-PT2 accepts either the SCF determinant or a correlated CAS-CI state as its reference.

.. tab:: Python API

   .. literalinclude:: ../../../_static/examples/python/effective_hamiltonian_constructor.py
      :language: python
      :start-after: # start-cell-dsrg-pt2-example
      :end-before: # end-cell-dsrg-pt2-example

.. tab:: C++ API

   .. literalinclude:: ../../../_static/examples/cpp/effective_hamiltonian_constructor.cpp
      :language: cpp
      :start-after: // start-cell-dsrg-pt2-example
      :end-before: // end-cell-dsrg-pt2-example

Related classes
---------------

- :class:`~qdk_chemistry.data.Wavefunction`: Provides the reference state
- :class:`~qdk_chemistry.data.Hamiltonian`: Represents the full-window input and target-space output Hamiltonians
- :class:`~qdk_chemistry.data.symmetry.SymmetryBlockedIndexSet`: Identifies the target orbital space while preserving symmetry blocks
- :doc:`HamiltonianConstructor <hamiltonian_constructor>`: Builds the input Hamiltonian over the orbital window

Further reading
---------------

- :doc:`ActiveSpaceSelector <active_space>`: Identifies orbital subspaces for correlated calculations
- :doc:`Settings <settings>`: Configures algorithm implementations
- :doc:`Factory Pattern <factory_pattern>`: Discovers, registers, and creates algorithm implementations
