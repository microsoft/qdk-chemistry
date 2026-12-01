# DSRG-PT2 reference fixture

`h7_doublet.npz` holds frozen DSRG-MRPT2 effective Hamiltonians exported from Forte 0.2.4 (revision `a6fa5f0`, with Psi4 1.10.2), used by `test_dsrg_pt2.py` to compare the `qdk_dsrg_pt2` operator with an independent implementation. Forte is not a test dependency, so the values are stored rather than regenerated.

The system is an H₇ doublet chain ($M_S = 1/2$) in STO-3G, with H at z = 0, 1.0, 2.4, 3.3, 4.7, 5.8 and 7.1 Å, on ROHF orbitals. Its seven-orbital window holds two core orbitals, a CAS(3,3) and two virtual orbitals. The reference is the FCI ground state of the CAS, the eigenvector of `bare_matrix` at `reference_energy`, and both runs use full cumulants, flow parameter $s = 0.5$ and `RELAX_REF ONCE`.

- `effective_*` is the operator of the $M_S = 1/2$ component, for unrestricted input.
- `averaged_*` was computed from $M_S$-averaged reference densities (Forte's spin-free RDMs, as with `DSRG_RDM_MS_AVG`), for restricted input.

The arrays cover the window of $n$ orbitals and the CAS of $m$ orbitals:

| Key | Content |
| --- | --- |
| `h`, `eri` | Window one-body integrals and chemist two-body integrals $(pq\vert rs)$ |
| `core_energy` | Scalar of the window Hamiltonian |
| `core` | Core orbitals of the window; the $m$ CAS orbitals follow them |
| `determinants` | CAS determinants: bit $p$ is alpha orbital $p$, bit $m + p$ beta orbital $p$ |
| `bare_matrix`, `reference_energy` | Window Hamiltonian in the CAS determinant basis, and the energy of the reference root |
| `effective_scalar`, `effective_h_a`, `effective_h_b` | Scalar and one-body blocks of the effective operator |
| `effective_v_aa`, `effective_v_bb` | Antisymmetrized $v_{pqrs}$ of $\tfrac14 \sum v_{pqrs}\, a^\dagger_p a^\dagger_q a_s a_r$ within one spin |
| `effective_v_ab` | $v_{pqrs}$ of $\sum v_{pqrs}\, a^\dagger_{p\alpha} a^\dagger_{q\beta} a_{s\beta} a_{r\alpha}$ |
| `effective_matrix` | Effective operator in the CAS determinant basis, including its scalar |

`averaged_*` arrays have the layout of the matching `effective_*` arrays.
