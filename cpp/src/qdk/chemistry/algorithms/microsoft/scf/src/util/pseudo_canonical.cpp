// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "util/pseudo_canonical.h"

#include <blas.hh>
#include <lapack.hh>
#include <vector>

#include "util/similarity_transform.h"

namespace qdk::chemistry::scf {

void pseudo_canonicalize_orbital_block(
    RowMajorMatrix& fock_block_output_eigenvectors, double* eigenvalues_out,
    Eigen::Block<RowMajorMatrix> orbital_block, int num_atomic_orbitals,
    int num_molecular_orbitals) {
  const int block_size =
      static_cast<int>(fock_block_output_eigenvectors.rows());
  if (block_size <= 0) {
    return;
  }
  fock_block_output_eigenvectors =
      0.5 * (fock_block_output_eigenvectors +
             fock_block_output_eigenvectors.transpose().eval());
  lapack::syev(lapack::Job::Vec, lapack::Uplo::Lower, block_size,
               fock_block_output_eigenvectors.data(), block_size,
               eigenvalues_out);
  fock_block_output_eigenvectors.transposeInPlace();
  RowMajorMatrix copied_orbitals = orbital_block;
  blas::gemm(blas::Layout::RowMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             num_atomic_orbitals, block_size, block_size, 1.0,
             copied_orbitals.data(), block_size,
             fock_block_output_eigenvectors.data(), block_size, 0.0,
             orbital_block.data(), num_molecular_orbitals);
}

PseudoCanonicalBlocks pseudo_canonicalize_spin_block(
    const RowMajorMatrix& F, RowMajorMatrix& C, int spin_index,
    int num_atomic_orbitals, int num_molecular_orbitals,
    int num_occupied_orbitals, double* eigenvalues_out) {
  const int num_virtual_orbitals =
      num_molecular_orbitals - num_occupied_orbitals;

  RowMajorMatrix F_mo =
      RowMajorMatrix::Zero(num_molecular_orbitals, num_molecular_orbitals);
  const double* C_block_ptr =
      C.data() + num_atomic_orbitals * num_molecular_orbitals * spin_index;
  const double* F_block_ptr =
      F.data() + num_atomic_orbitals * num_atomic_orbitals * spin_index;
  std::vector<double> atba_workspace(static_cast<size_t>(num_atomic_orbitals) *
                                     num_molecular_orbitals);
  similarity_transform(
      blas::Layout::RowMajor, num_molecular_orbitals, num_atomic_orbitals, 1.0,
      C_block_ptr, num_molecular_orbitals, F_block_ptr, num_atomic_orbitals,
      0.0, F_mo.data(), num_molecular_orbitals, &atba_workspace);

  PseudoCanonicalBlocks blocks;
  blocks.U_occ = F_mo.block(0, 0, num_occupied_orbitals, num_occupied_orbitals);
  auto C_occ_view = C.block(num_atomic_orbitals * spin_index, 0,
                            num_atomic_orbitals, num_occupied_orbitals);
  pseudo_canonicalize_orbital_block(blocks.U_occ, eigenvalues_out, C_occ_view,
                                    num_atomic_orbitals,
                                    num_molecular_orbitals);

  blocks.U_virt = F_mo.block(num_occupied_orbitals, num_occupied_orbitals,
                             num_virtual_orbitals, num_virtual_orbitals);
  auto C_virt_view =
      C.block(num_atomic_orbitals * spin_index, num_occupied_orbitals,
              num_atomic_orbitals, num_virtual_orbitals);
  pseudo_canonicalize_orbital_block(
      blocks.U_virt, eigenvalues_out + num_occupied_orbitals, C_virt_view,
      num_atomic_orbitals, num_molecular_orbitals);
  return blocks;
}

PseudoCanonicalBlocks pseudo_canonicalize_rohf_orbitals(
    const RowMajorMatrix& F, RowMajorMatrix& C, int num_atomic_orbitals,
    int num_molecular_orbitals, int num_alpha_electrons, int num_beta_electrons,
    double* eigenvalues_out) {
  const int num_closed_orbitals = num_beta_electrons;
  const int num_open_orbitals = num_alpha_electrons - num_beta_electrons;
  const int num_occupied_orbitals = num_alpha_electrons;
  const int num_virtual_orbitals =
      num_molecular_orbitals - num_occupied_orbitals;

  RowMajorMatrix F_avg =
      0.5 * (F.block(0, 0, num_atomic_orbitals, num_atomic_orbitals) +
             F.block(num_atomic_orbitals, 0, num_atomic_orbitals,
                     num_atomic_orbitals));
  RowMajorMatrix F_mo =
      RowMajorMatrix::Zero(num_molecular_orbitals, num_molecular_orbitals);
  std::vector<double> atba_workspace(static_cast<size_t>(num_atomic_orbitals) *
                                     num_molecular_orbitals);
  similarity_transform(
      blas::Layout::RowMajor, num_molecular_orbitals, num_atomic_orbitals, 1.0,
      C.data(), num_molecular_orbitals, F_avg.data(), num_atomic_orbitals, 0.0,
      F_mo.data(), num_molecular_orbitals, &atba_workspace);

  PseudoCanonicalBlocks blocks;
  blocks.U_occ = F_mo.block(0, 0, num_closed_orbitals, num_closed_orbitals);
  auto C_closed_view = C.block(0, 0, num_atomic_orbitals, num_closed_orbitals);
  pseudo_canonicalize_orbital_block(blocks.U_occ, eigenvalues_out,
                                    C_closed_view, num_atomic_orbitals,
                                    num_molecular_orbitals);

  blocks.U_open = F_mo.block(num_closed_orbitals, num_closed_orbitals,
                             num_open_orbitals, num_open_orbitals);
  auto C_open_view =
      C.block(0, num_closed_orbitals, num_atomic_orbitals, num_open_orbitals);
  pseudo_canonicalize_orbital_block(
      blocks.U_open, eigenvalues_out + num_closed_orbitals, C_open_view,
      num_atomic_orbitals, num_molecular_orbitals);

  blocks.U_virt = F_mo.block(num_occupied_orbitals, num_occupied_orbitals,
                             num_virtual_orbitals, num_virtual_orbitals);
  auto C_virt_view = C.block(0, num_occupied_orbitals, num_atomic_orbitals,
                             num_virtual_orbitals);
  pseudo_canonicalize_orbital_block(
      blocks.U_virt, eigenvalues_out + num_occupied_orbitals, C_virt_view,
      num_atomic_orbitals, num_molecular_orbitals);
  return blocks;
}

}  // namespace qdk::chemistry::scf
