// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "mo_transforms.hpp"

#include <qdk/chemistry/scf/util/blas_threads.h>

#include <Eigen/Dense>
#include <algorithm>
#include <blas.hh>
#include <cstddef>
#include <limits>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qdk::chemistry::utils {

void rotate_axes(const double* input, double* output, Eigen::Index size,
                 std::span<const Eigen::MatrixXd* const> rotations) {
  if (size == 0) return;
  if (rotations.empty()) {
    if (output != input) std::copy_n(input, size, output);
    return;
  }
  constexpr Eigen::Index panel = 1024;
  const bool alias_odd = input == output && rotations.size() % 2 == 1;
  std::vector<double> scratch(rotations.size() == 1 && !alias_odd
                                  ? std::size_t{0}
                                  : static_cast<std::size_t>(size));
  const bool write_scratch_first = rotations.size() % 2 == 0 || alias_odd;
  double* cur = write_scratch_first ? output : scratch.data();
  double* nxt = write_scratch_first ? scratch.data() : output;
  const qdk::chemistry::scf::util::ScopedBlasThreads blas_thread_guard;
  for (std::size_t pass = 0; pass < rotations.size(); ++pass) {
    const double* in = pass == 0 ? input : cur;
    const Eigen::MatrixXd& rot = *rotations[pass];
    const Eigen::Index n = rot.rows(), cols = size / n;
    const Eigen::Index panels = (cols + panel - 1) / panel;
    const bool pack = cols > std::numeric_limits<int>::max();
#pragma omp parallel for schedule(static) if (size >= min_parallel_work)
    for (Eigen::Index index = 0; index < panels; ++index) {
      const Eigen::Index begin = index * panel;
      const Eigen::Index width = std::min(panel, cols - begin);
      if (pack) {
        std::vector<double> tile(static_cast<std::size_t>(width * n));
        for (Eigen::Index row = 0; row < n; ++row)
          std::copy_n(in + row * cols + begin, width,
                      tile.data() + row * width);
        blas::gemm(blas::Layout::ColMajor, blas::Op::Trans, blas::Op::Trans, n,
                   width, n, 1.0, rot.data(), n, tile.data(), width, 0.0,
                   nxt + begin * n, n);
      } else {
        blas::gemm(blas::Layout::ColMajor, blas::Op::Trans, blas::Op::Trans, n,
                   width, n, 1.0, rot.data(), n, in + begin, cols, 0.0,
                   nxt + begin * n, n);
      }
    }
    std::swap(cur, nxt);
  }
  if (alias_odd) std::copy_n(cur, size, output);
}

std::array<Eigen::MatrixXd, 2> generalized_fock_matrices(
    std::array<Eigen::MatrixXd, 2> base, const TwoBodyBlocks& two_body,
    const std::vector<int>& orbitals,
    const std::array<Eigen::MatrixXd, 2>& density, int norb, bool spin_free) {
  const int m = static_cast<int>(orbitals.size());
  if (m == 0) return base;
  const Eigen::Index pairs = static_cast<Eigen::Index>(norb) * norb;
  const double* mixed = two_body[1].get().data();
  [[maybe_unused]] const Eigen::Index work =
      static_cast<Eigen::Index>(m) * m * pairs;
  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin) {
    const double* same = two_body[2 * spin].get().data();
    RowMatrix delta = RowMatrix::Zero(norb, norb);
#pragma omp parallel for schedule(static) if (work >= min_parallel_work)
    for (int p = 0; p < norb; ++p) {
      double* out = delta.data() + static_cast<Eigen::Index>(p) * norb;
      for (int q = 0; q < norb; ++q) {
        const Eigen::Index pq =
            (static_cast<Eigen::Index>(p) * norb + q) * pairs;
        double coulomb = 0.0;
        for (int a = 0; a < m; ++a) {
          const Eigen::Index u = static_cast<Eigen::Index>(orbitals[a]) * norb;
          for (int b = 0; b < m; ++b) {
            const double w_own = density[spin](a, b);
            const double w_mixed =
                (!spin_free && spin == 0) ? density[1](a, b) : 0.0;
            if (w_own == 0.0 && w_mixed == 0.0) continue;
            const Eigen::Index uv = u + orbitals[b];
            coulomb += (spin_free ? 2.0 : 1.0) * w_own * same[pq + uv] +
                       w_mixed * mixed[pq + uv];
          }
        }
        out[q] += coulomb;
      }
      for (int a = 0; a < m; ++a) {
        const int u = orbitals[a];
        const Eigen::Index pu =
            (static_cast<Eigen::Index>(p) * norb + u) * pairs;
        for (int b = 0; b < m; ++b) {
          const int v = orbitals[b];
          const double weight = density[spin](a, b);
          if (weight != 0.0) {
            const double* exch =
                same + pu + static_cast<Eigen::Index>(v) * norb;
            for (int q = 0; q < norb; ++q) out[q] -= weight * exch[q];
          }
          if (!spin_free && spin == 1) {
            const double ba_weight = density[0](a, b);
            if (ba_weight != 0.0) {
              const double* ba =
                  mixed + (static_cast<Eigen::Index>(u) * norb + v) * pairs +
                  static_cast<Eigen::Index>(p) * norb;
              for (int q = 0; q < norb; ++q) out[q] += ba_weight * ba[q];
            }
          }
        }
      }
    }
    auto& block = base[spin];
    block += delta;
    block = 0.5 * (block + block.transpose()).eval();
  }
  if (spin_free) base[1] = base[0];
  return base;
}

SemicanonicalRotation semicanonical_rotation(
    const Eigen::MatrixXd& fock, const std::vector<std::vector<int>>& blocks,
    double tolerance) {
  SemicanonicalRotation out{Eigen::MatrixXd::Identity(fock.rows(), fock.cols()),
                            std::vector<bool>(blocks.size(), false)};
  for (std::size_t index = 0; index < blocks.size(); ++index) {
    const auto& block = blocks[index];
    if (block.size() < 2) continue;
    Eigen::MatrixXd sub = fock(block, block);
    sub = 0.5 * (sub + sub.transpose()).eval();
    Eigen::MatrixXd off_diagonal = sub;
    off_diagonal.diagonal().setZero();
    if (off_diagonal.cwiseAbs().maxCoeff() <= tolerance) continue;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sub);
    if (solver.info() != Eigen::Success)
      throw std::runtime_error("Fock block diagonalization failed.");
    out.matrix(block, block) = solver.eigenvectors();
    out.block_rotated[index] = true;
  }
  return out;
}

Eigen::MatrixXd rotate_one_body(const Eigen::MatrixXd& one_body,
                                const Eigen::MatrixXd& rotation) {
  return rotation.transpose() * one_body * rotation;
}

Eigen::VectorXd rotate_two_body(const Eigen::VectorXd& two_body,
                                const Eigen::MatrixXd& first_pair,
                                const Eigen::MatrixXd& second_pair, int norb) {
  const auto n = static_cast<std::size_t>(norb);
  Eigen::VectorXd result(static_cast<Eigen::Index>(tensor_size({n, n, n, n})));
  const std::array<const Eigen::MatrixXd*, 4> rotations{
      &first_pair, &first_pair, &second_pair, &second_pair};
  rotate_axes(two_body.data(), result.data(), result.size(), rotations);
  return result;
}

}  // namespace qdk::chemistry::utils
