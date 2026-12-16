// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <qdk/chemistry/scf/core/types.h>

namespace qdk::chemistry::scf {

/**
 * @brief Eigenvector block rotations produced by pseudo-canonicalization.
 *
 * For RHF/UHF, U_occ and U_virt hold the occupied and virtual block rotations
 * and U_open is empty. For ROHF, U_occ, U_open, and U_virt hold the closed,
 * open-shell, and virtual block rotations.
 */
struct PseudoCanonicalBlocks {
  RowMajorMatrix U_occ;
  RowMajorMatrix U_open;
  RowMajorMatrix U_virt;
};

/**
 * @brief Diagonalize a symmetric MO Fock sub-block and rotate orbital columns.
 *
 * Computes eigenpairs of @p fock_block_output_eigenvectors via LAPACK `syev`,
 * stores eigenvalues into @p eigenvalues_out, replaces
 * @p fock_block_output_eigenvectors with the eigenvector rotation matrix U,
 * and updates @p orbital_block <- orbital_block * U in place.
 */
void pseudo_canonicalize_orbital_block(
    RowMajorMatrix& fock_block_output_eigenvectors, double* eigenvalues_out,
    Eigen::Block<RowMajorMatrix> orbital_block, int num_atomic_orbitals,
    int num_molecular_orbitals);

/**
 * @brief Pseudo-canonicalize one spin block (RHF or one UHF spin channel).
 *
 * Transforms the spin block's Fock matrix to the MO basis, block-diagonalizes
 * the occupied and virtual subspaces, rotates @p C in place, writes eigenvalues
 * into @p eigenvalues_out, and returns the occupied/virtual rotation matrices.
 */
PseudoCanonicalBlocks pseudo_canonicalize_spin_block(
    const RowMajorMatrix& F, RowMajorMatrix& C, int spin_index,
    int num_atomic_orbitals, int num_molecular_orbitals,
    int num_occupied_orbitals, double* eigenvalues_out);

/**
 * @brief Pseudo-canonicalize ROHF orbitals using the 0.5 * (F_alpha + F_beta)
 * convention on the closed, open-shell, and virtual blocks.
 *
 * Rotates @p C in place, writes eigenvalues into @p eigenvalues_out, and
 * returns the closed (U_occ), open-shell (U_open), and virtual (U_virt)
 * rotation matrices.
 */
PseudoCanonicalBlocks pseudo_canonicalize_rohf_orbitals(
    const RowMajorMatrix& F, RowMajorMatrix& C, int num_atomic_orbitals,
    int num_molecular_orbitals, int num_alpha_electrons, int num_beta_electrons,
    double* eigenvalues_out);

}  // namespace qdk::chemistry::scf
