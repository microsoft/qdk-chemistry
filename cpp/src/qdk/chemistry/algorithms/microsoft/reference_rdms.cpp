// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "reference_rdms.hpp"

#include <qdk/chemistry/scf/util/blas_threads.h>

#include <Eigen/Core>
#include <Eigen/QR>
#include <SeQuant/core/context.hpp>
#include <SeQuant/core/density.hpp>
#include <SeQuant/core/expr.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <SeQuant/domain/mbpt/rdm.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <blas.hh>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "utils.hpp"

namespace qdk::chemistry::algorithms::microsoft::reference_rdms {
namespace {

namespace sq = sequant;
using utils::min_parallel_work;
using utils::microsoft::binomial_coefficient;

constexpr std::size_t max_rank = 3;
constexpr double normalization_tolerance = 1e-12;
// Doubles per panel of annihilated vectors, and the Gram tile edge.
constexpr std::size_t panel_elements = std::size_t{1} << 21;
constexpr Eigen::Index gram_tile = 64;

std::size_t power(std::size_t base, std::size_t exponent) {
  std::array<std::size_t, 2 * max_rank> extents;
  extents.fill(base);
  return utils::tensor_size(std::span(extents.data(), exponent));
}

std::vector<std::size_t> occupied_orbitals(const SpinString& string) {
  std::vector<std::size_t> occupied;
  for (std::size_t word = 0; word < string.size(); ++word) {
    for (std::uint64_t bits = string[word]; bits != 0; bits &= bits - 1)
      occupied.push_back((word << 6) +
                         static_cast<std::size_t>(std::countr_zero(bits)));
  }
  return occupied;
}

// Determinant coefficients in compressed-row form by alpha string.
struct Expansion {
  struct Entry {
    std::size_t beta;
    double coefficient;
  };
  std::array<std::vector<SpinString>, 2> strings;
  std::vector<std::size_t> row_offsets;
  std::vector<Entry> entries;
};

// The strings left by annihilating each subset of `count` occupied orbitals
// from every string, grouped by remainder in compressed-row form.
struct Annihilations {
  struct Entry {
    std::size_t subset, string;
    double sign;
  };
  std::vector<std::size_t> offsets{0};
  std::vector<Entry> entries;
};

Annihilations annihilate(const std::vector<SpinString>& strings,
                         std::size_t count) {
  std::vector<std::pair<SpinString, Annihilations::Entry>> items;
  std::array<std::size_t, max_rank> chosen{};
  auto emit = [&](auto& self, std::size_t s,
                  const std::vector<std::size_t>& occ, std::size_t start,
                  std::size_t depth, std::size_t rank,
                  std::size_t parity) -> void {
    if (depth == count) {
      SpinString remainder = strings[s];
      for (std::size_t j = 0; j < count; ++j)
        remainder[chosen[j] >> 6] &= ~(std::uint64_t{1} << (chosen[j] & 63));
      items.push_back(
          {std::move(remainder), {rank, s, parity % 2 == 0 ? 1.0 : -1.0}});
      return;
    }
    const std::size_t limit = occ.size() - (count - depth);
    for (std::size_t idx = start; idx <= limit; ++idx) {
      chosen[depth] = occ[idx];
      self(self, s, occ, idx + 1, depth + 1,
           rank + binomial_coefficient(occ[idx], depth + 1),
           parity + (idx - depth));
    }
  };
  for (std::size_t s = 0; s < strings.size(); ++s) {
    if (count == 0) {
      items.push_back({strings[s], {0, s, 1.0}});
      continue;
    }
    const auto occ = occupied_orbitals(strings[s]);
    if (occ.size() < count) continue;
    emit(emit, s, occ, 0, 0, 0, 0);
  }
  std::sort(items.begin(), items.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.first, lhs.second.subset) <
           std::tie(rhs.first, rhs.second.subset);
  });
  Annihilations result;
  result.entries.reserve(items.size());
  for (std::size_t k = 0; k < items.size(); ++k) {
    if (k > 0 && items[k].first != items[k - 1].first)
      result.offsets.push_back(k);
    result.entries.push_back(items[k].second);
  }
  if (!items.empty()) result.offsets.push_back(items.size());
  return result;
}

// Subset rank and sorting sign of every ordered tuple of `count` orbitals,
// row-major; tuples that repeat an orbital have sign zero.
struct TupleOrder {
  std::vector<std::size_t> rank;
  std::vector<double> sign;
};

TupleOrder order_tuples(std::size_t orbitals, std::size_t count) {
  const std::size_t tuples = power(orbitals, count);
  TupleOrder result{std::vector<std::size_t>(tuples, 0),
                    std::vector<double>(tuples, 0.0)};
  std::array<std::size_t, max_rank> modes{};
  for (std::size_t tuple = 0; tuple < tuples; ++tuple) {
    for (std::size_t k = 0; k < count; ++k)
      modes[k] = tuple / power(orbitals, count - 1 - k) % orbitals;
    int inversions = 0;
    bool repeated = false;
    for (std::size_t a = 0; a < count && !repeated; ++a)
      for (std::size_t b = a + 1; b < count; ++b) {
        if (modes[a] == modes[b]) {
          repeated = true;
          break;
        }
        if (modes[a] > modes[b]) ++inversions;
      }
    if (repeated) continue;
    std::sort(modes.begin(),
              modes.begin() + static_cast<std::ptrdiff_t>(count));
    std::size_t rank = 0;
    for (std::size_t j = 0; j < count; ++j)
      rank += binomial_coefficient(modes[j], j + 1);
    result.rank[tuple] = rank;
    result.sign[tuple] = inversions % 2 == 0 ? 1.0 : -1.0;
  }
  return result;
}

struct BetaAnnihilations {
  struct Entry {
    std::size_t remainder, subset;
    double sign;
  };
  std::vector<std::size_t> offsets;
  std::vector<Entry> entries;
};

BetaAnnihilations group_by_beta_string(const Annihilations& rhs,
                                       std::size_t beta_strings) {
  const std::size_t beta_remainders = rhs.offsets.size() - 1;
  BetaAnnihilations result{
      std::vector<std::size_t>(beta_strings + 1, 0),
      std::vector<BetaAnnihilations::Entry>(rhs.entries.size())};
  for (const auto& entry : rhs.entries) ++result.offsets[entry.string + 1];
  std::partial_sum(result.offsets.begin(), result.offsets.end(),
                   result.offsets.begin());
  std::vector<std::size_t> cursor = result.offsets;
  for (std::size_t b = 0; b < beta_remainders; ++b)
    for (auto j = rhs.offsets[b]; j < rhs.offsets[b + 1]; ++j) {
      const auto& e = rhs.entries[j];
      result.entries[cursor[e.string]++] = {b, e.subset, e.sign};
    }
  return result;
}

// Gram matrix over sorted creator tuples t of the annihilated vectors a_t|Psi>.
Eigen::MatrixXd build_rdm_gram(const Expansion& expansion,
                               const Annihilations& lhs,
                               const Annihilations& rhs,
                               std::size_t alpha_tuples,
                               std::size_t beta_tuples) {
  const std::size_t width = alpha_tuples * beta_tuples;
  const std::size_t alpha_remainders = lhs.offsets.size() - 1,
                    beta_remainders = rhs.offsets.size() - 1;
  Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(width, width);
  if (alpha_remainders == 0 || beta_remainders == 0 || width == 0) return gram;

  const auto rhs_by_string =
      group_by_beta_string(rhs, expansion.strings[1].size());
  std::vector<std::size_t> touches(alpha_remainders, 0);
  std::size_t max_total_cols = 0;
  for (std::size_t a = 0; a < alpha_remainders; ++a) {
    std::size_t count = 0;
    for (auto i = lhs.offsets[a]; i < lhs.offsets[a + 1]; ++i) {
      const std::size_t sa = lhs.entries[i].string;
      for (auto e = expansion.row_offsets[sa];
           e < expansion.row_offsets[sa + 1]; ++e) {
        const std::size_t sb = expansion.entries[e].beta;
        count += rhs_by_string.offsets[sb + 1] - rhs_by_string.offsets[sb];
      }
    }
    touches[a] = count;
    max_total_cols += std::min(beta_remainders, count);
  }
  if (max_total_cols == 0) return gram;

  const std::size_t panel_rows =
      std::max<std::size_t>(1, panel_elements / width);
  Eigen::MatrixXd panel(width, std::min(max_total_cols, panel_rows));
  // Lower-triangle tiles of the Gram matrix.
  std::vector<std::pair<Eigen::Index, Eigen::Index>> tiles;
  for (Eigen::Index i = 0; i < gram.rows(); i += gram_tile)
    for (Eigen::Index j = 0; j <= i; j += gram_tile) tiles.emplace_back(i, j);
  const auto tile_count = static_cast<Eigen::Index>(tiles.size());
  const qdk::chemistry::scf::util::ScopedBlasThreads blas_thread_guard;
  const auto accumulate_gram = [&](Eigen::Index active_cols) {
    if (active_cols == 0) return;
    [[maybe_unused]] const bool parallel_gemm =
        active_cols * gram.rows() >= min_parallel_work;
#pragma omp parallel for schedule(dynamic, \
                                      1) if (parallel_gemm && tile_count > 1)
    for (Eigen::Index tile = 0; tile < tile_count; ++tile) {
      const Eigen::Index i = tiles[tile].first, j = tiles[tile].second;
      blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans,
                 std::min(gram_tile, gram.rows() - i),
                 std::min(gram_tile, gram.rows() - j), active_cols, 1.0,
                 panel.data() + i, panel.rows(), panel.data() + j, panel.rows(),
                 1.0, &gram(i, j), gram.rows());
    }
  };
  const auto find_coeff = [&](std::size_t sa, std::size_t sb) -> double {
    const auto begin = expansion.entries.begin() +
                       static_cast<std::ptrdiff_t>(expansion.row_offsets[sa]);
    const auto end = expansion.entries.begin() +
                     static_cast<std::ptrdiff_t>(expansion.row_offsets[sa + 1]);
    const auto it = std::lower_bound(
        begin, end, sb,
        [](const Expansion::Entry& e, std::size_t b) { return e.beta < b; });
    return it != end && it->beta == sb ? it->coefficient : 0.0;
  };

  std::size_t a_begin = 0;
  while (a_begin < alpha_remainders) {
    if (touches[a_begin] == 0) {
      ++a_begin;
      continue;
    }
    const std::size_t first_cols = std::min(beta_remainders, touches[a_begin]);
    if (first_cols > panel_rows ||
        (alpha_remainders == 1 && beta_remainders > 1 &&
         touches[a_begin] >= beta_remainders)) {
      std::vector<std::uint8_t> nonzero(static_cast<std::size_t>(panel.cols()));
      for (std::size_t b_begin = 0; b_begin < beta_remainders;
           b_begin += panel_rows) {
        const auto count = static_cast<Eigen::Index>(
            std::min(panel_rows, beta_remainders - b_begin));
        [[maybe_unused]] const bool parallel =
            count * gram.rows() >= min_parallel_work;
#pragma omp parallel for schedule(static) if (parallel)
        for (Eigen::Index column = 0; column < count; ++column) {
          const std::size_t b = b_begin + static_cast<std::size_t>(column);
          auto values = panel.col(column);
          bool has_nonzero = false;
          for (auto i = lhs.offsets[a_begin]; i < lhs.offsets[a_begin + 1];
               ++i) {
            const auto& x = lhs.entries[i];
            for (auto j = rhs.offsets[b]; j < rhs.offsets[b + 1]; ++j) {
              const auto& y = rhs.entries[j];
              const double coeff = find_coeff(x.string, y.string);
              if (coeff == 0.0) continue;
              if (!has_nonzero) {
                values.setZero();
                has_nonzero = true;
              }
              values[x.subset * beta_tuples + y.subset] =
                  x.sign * y.sign * coeff;
            }
          }
          nonzero[static_cast<std::size_t>(column)] = has_nonzero ? 1 : 0;
        }
        Eigen::Index active_cols = 0;
        for (Eigen::Index column = 0; column < count; ++column) {
          if (!nonzero[static_cast<std::size_t>(column)]) continue;
          if (active_cols != column) panel.col(active_cols) = panel.col(column);
          ++active_cols;
        }
        accumulate_gram(active_cols);
      }
      ++a_begin;
      continue;
    }

    std::size_t a_end = a_begin;
    std::size_t chunk_cols = 0, chunk_touches = 0;
    while (a_end < alpha_remainders) {
      const std::size_t need = std::min(beta_remainders, touches[a_end]);
      if (chunk_cols + need > panel_rows) break;
      chunk_cols += need;
      chunk_touches += touches[a_end];
      ++a_end;
    }
    const auto chunk_count = static_cast<Eigen::Index>(a_end - a_begin);
    std::vector<std::vector<std::size_t>> active_b(
        static_cast<std::size_t>(chunk_count));
    [[maybe_unused]] const bool parallel_discover =
        static_cast<std::ptrdiff_t>(chunk_touches) >= min_parallel_work &&
        chunk_count > 1;
#pragma omp parallel for schedule(dynamic, 1) if (parallel_discover)
    for (Eigen::Index k = 0; k < chunk_count; ++k) {
      const std::size_t a = a_begin + static_cast<std::size_t>(k);
      if (touches[a] == 0) continue;
      auto& bs = active_b[static_cast<std::size_t>(k)];
      if (touches[a] < beta_remainders) {
        bs.reserve(touches[a]);
        for (auto i = lhs.offsets[a]; i < lhs.offsets[a + 1]; ++i) {
          const std::size_t sa = lhs.entries[i].string;
          for (auto e = expansion.row_offsets[sa];
               e < expansion.row_offsets[sa + 1]; ++e) {
            const std::size_t sb = expansion.entries[e].beta;
            for (auto j = rhs_by_string.offsets[sb];
                 j < rhs_by_string.offsets[sb + 1]; ++j)
              bs.push_back(rhs_by_string.entries[j].remainder);
          }
        }
        std::sort(bs.begin(), bs.end());
        bs.erase(std::unique(bs.begin(), bs.end()), bs.end());
      } else {
        std::vector<std::uint8_t> seen(beta_remainders, 0);
        for (auto i = lhs.offsets[a]; i < lhs.offsets[a + 1]; ++i) {
          const std::size_t sa = lhs.entries[i].string;
          for (auto e = expansion.row_offsets[sa];
               e < expansion.row_offsets[sa + 1]; ++e) {
            const std::size_t sb = expansion.entries[e].beta;
            for (auto j = rhs_by_string.offsets[sb];
                 j < rhs_by_string.offsets[sb + 1]; ++j)
              seen[rhs_by_string.entries[j].remainder] = 1;
          }
        }
        for (std::size_t b = 0; b < beta_remainders; ++b)
          if (seen[b]) bs.push_back(b);
      }
    }
    std::vector<Eigen::Index> col_offsets(
        static_cast<std::size_t>(chunk_count) + 1, 0);
    for (Eigen::Index k = 0; k < chunk_count; ++k)
      col_offsets[static_cast<std::size_t>(k) + 1] =
          col_offsets[static_cast<std::size_t>(k)] +
          static_cast<Eigen::Index>(
              active_b[static_cast<std::size_t>(k)].size());
    const Eigen::Index active_cols = col_offsets.back();
    [[maybe_unused]] const bool parallel_fill =
        active_cols * gram.rows() >= min_parallel_work && chunk_count > 1;
#pragma omp parallel for schedule(dynamic, 1) if (parallel_fill)
    for (Eigen::Index k = 0; k < chunk_count; ++k) {
      const auto& bs = active_b[static_cast<std::size_t>(k)];
      if (bs.empty()) continue;
      const std::size_t a = a_begin + static_cast<std::size_t>(k);
      const Eigen::Index base_col = col_offsets[static_cast<std::size_t>(k)];
      const auto ncols = static_cast<Eigen::Index>(bs.size());
      panel.middleCols(base_col, ncols).setZero();
      const bool use_table = touches[a] >= beta_remainders;
      std::vector<Eigen::Index> col_of_b;
      if (use_table) {
        col_of_b.assign(beta_remainders, 0);
        for (Eigen::Index c = 0; c < ncols; ++c)
          col_of_b[bs[static_cast<std::size_t>(c)]] = c;
      }
      for (auto i = lhs.offsets[a]; i < lhs.offsets[a + 1]; ++i) {
        const auto& x = lhs.entries[i];
        const Eigen::Index row_base =
            static_cast<Eigen::Index>(x.subset * beta_tuples);
        for (auto e = expansion.row_offsets[x.string];
             e < expansion.row_offsets[x.string + 1]; ++e) {
          const auto& det = expansion.entries[e];
          const double scale = x.sign * det.coefficient;
          for (auto j = rhs_by_string.offsets[det.beta];
               j < rhs_by_string.offsets[det.beta + 1]; ++j) {
            const auto& y = rhs_by_string.entries[j];
            const Eigen::Index col =
                use_table
                    ? col_of_b[y.remainder]
                    : static_cast<Eigen::Index>(
                          std::lower_bound(bs.begin(), bs.end(), y.remainder) -
                          bs.begin());
            panel(row_base + static_cast<Eigen::Index>(y.subset),
                  base_col + col) = scale * y.sign;
          }
        }
      }
    }
    accumulate_gram(active_cols);
    a_begin = a_end;
  }
  return gram;
}

// Expands the lower-triangular Gram matrix over sorted tuples to the full
// ordered creator/annihilator tensor block.
std::vector<double> expand_rdm_gram(const Eigen::MatrixXd& gram,
                                    std::size_t orbitals, std::size_t alpha,
                                    std::size_t beta, std::size_t beta_tuples) {
  const auto alpha_order = order_tuples(orbitals, alpha);
  const auto beta_order = order_tuples(orbitals, beta);
  const std::size_t alpha_count = power(orbitals, alpha),
                    beta_count = power(orbitals, beta),
                    creator_count = alpha_count * beta_count;
  std::vector<double> block(creator_count * creator_count, 0.0);
  const auto creators = static_cast<Eigen::Index>(creator_count);
#pragma omp parallel for schedule(                             \
        static) if (static_cast<Eigen::Index>(block.size()) >= \
                        min_parallel_work)
  for (Eigen::Index c_flat = 0; c_flat < creators; ++c_flat) {
    const std::size_t ca = static_cast<std::size_t>(c_flat) / beta_count,
                      cb = static_cast<std::size_t>(c_flat) % beta_count;
    const double c_sign = alpha_order.sign[ca] * beta_order.sign[cb];
    if (c_sign == 0.0) continue;
    const std::size_t row =
        alpha_order.rank[ca] * beta_tuples + beta_order.rank[cb];
    double* out =
        block.data() + static_cast<std::size_t>(c_flat) * creator_count;
    for (std::size_t aa = 0; aa < alpha_count; ++aa) {
      const double ca_sign = c_sign * alpha_order.sign[aa];
      if (ca_sign == 0.0) {
        out += beta_count;
        continue;
      }
      const std::size_t col_base = alpha_order.rank[aa] * beta_tuples;
      for (std::size_t ab = 0; ab < beta_count; ++ab) {
        const double sign = ca_sign * beta_order.sign[ab];
        if (sign != 0.0) {
          const std::size_t column = col_base + beta_order.rank[ab];
          *out = sign * gram(std::max(row, column), std::min(row, column));
        }
        ++out;
      }
    }
  }
  return block;
}

std::vector<double> make_rdm_block(const Expansion& expansion,
                                   std::size_t orbitals, std::size_t alpha,
                                   std::size_t beta) {
  const auto lhs = annihilate(expansion.strings[0], alpha);
  const auto rhs = annihilate(expansion.strings[1], beta);
  const std::size_t alpha_tuples = binomial_coefficient(orbitals, alpha),
                    beta_tuples = binomial_coefficient(orbitals, beta);
  const Eigen::MatrixXd gram =
      build_rdm_gram(expansion, lhs, rhs, alpha_tuples, beta_tuples);
  return expand_rdm_gram(gram, orbitals, alpha, beta, beta_tuples);
}

SpinBlocks make_rdm(const Expansion& expansion, std::size_t orbitals,
                    std::size_t rank) {
  SpinBlocks blocks;
  for (std::size_t beta = 0; beta <= rank; ++beta)
    blocks.push_back(make_rdm_block(expansion, orbitals, rank - beta, beta));
  return blocks;
}

// Each factor's axes list its creator then annihilator slots as positions in
// [0, 2 * rank), creators first.
struct CumulantFactor {
  std::vector<std::size_t> axes;
};

struct CumulantTerm {
  double coefficient;
  std::vector<CumulantFactor> factors;
};

std::vector<CumulantTerm> make_cumulant_expansion(std::size_t rank) {
  sq::Context context(
      {.index_basis_registry_shared_ptr = sq::mbpt::make_mr_spaces(),
       .vacuum = sq::Vacuum::MultiProduct});
  auto restore_context = sq::set_scoped_default_context(context);

  std::map<sq::Index, std::size_t> axes;
  sq::container::set<sq::Index> external;
  std::vector<sq::Index> creators;
  std::vector<sq::Index> annihilators;
  creators.reserve(rank);
  annihilators.reserve(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    const auto creator = sq::Index(L"u_" + std::to_wstring(i + 1));
    const auto annihilator = sq::Index(L"u_" + std::to_wstring(i + rank + 1));
    axes.emplace(creator, i);
    axes.emplace(annihilator, i + rank);
    external.insert(creator);
    external.insert(annihilator);
    creators.push_back(creator);
    annihilators.push_back(annihilator);
  }
  context.set(
      sq::CanonicalizeOptions::default_options().copy_and_set(external));
  auto restore_names = sq::set_scoped_default_context(context);

  const auto cumulant =
      sq::density::make_cumulant(sq::bra<std::vector<sq::Index>>(annihilators),
                                 sq::ket<std::vector<sq::Index>>(creators));
  const auto expression =
      sq::mbpt::decompositions::cumulant_to_density(cumulant);

  std::vector<CumulantTerm> terms;
  const auto serialize = [&](const sq::ExprPtr& term) {
    double coefficient = 1.0;
    std::vector<sq::ExprPtr> factors{term};
    if (term->is<sq::Product>()) {
      const auto& product = term->as<sq::Product>();
      coefficient = sq::Constant(product.scalar()).value<double>();
      factors.assign(product.factors().begin(), product.factors().end());
    }

    CumulantTerm output{coefficient, {}};
    for (const auto& factor : factors) {
      if (factor->is<sq::Constant>()) {
        output.coefficient *= factor->as<sq::Constant>().value<double>();
      } else if (factor->is<sq::Tensor>()) {
        const auto& tensor = factor->as<sq::Tensor>();
        if (tensor.label() != sq::density::rdm_label() ||
            tensor.bra_rank() != tensor.ket_rank()) {
          throw std::logic_error(
              "Unexpected tensor in a cumulant decomposition.");
        }
        CumulantFactor density_factor;
        density_factor.axes.reserve(2 * tensor.rank());
        for (const auto& index : tensor.ket()) {
          density_factor.axes.push_back(axes.at(index));
        }
        for (const auto& index : tensor.bra()) {
          density_factor.axes.push_back(axes.at(index));
        }
        output.factors.push_back(std::move(density_factor));
      } else {
        throw std::logic_error(
            "Unexpected factor in a cumulant decomposition.");
      }
    }
    if (output.coefficient != 0.0) terms.push_back(std::move(output));
  };

  if (expression->is<sq::Sum>()) {
    for (const auto& term : *expression) serialize(term);
  } else {
    serialize(expression);
  }
  return terms;
}

// A cumulant term restricted to one spin block: each factor reads its own
// spin block at the listed element axes.
struct BlockFactor {
  const double* data = nullptr;
  std::array<std::uint8_t, 2 * max_rank> axes{};
  std::uint8_t length = 0;
};

struct BlockTerm {
  double coefficient = 0.0;
  std::array<BlockFactor, max_rank> fixed{};
  std::uint8_t fixed_count = 0;
  BlockFactor varying{};
  std::size_t varying_stride = 1;
};

std::vector<double> make_cumulant_block(
    const ReferenceRdms& rdms, const SpinBlocks& three,
    const std::vector<CumulantTerm>& expansion, std::size_t orbitals,
    std::size_t rank, std::size_t beta) {
  std::vector<int> spins(2 * rank);
  for (std::size_t axis = 0; axis < spins.size(); ++axis)
    spins[axis] = axis % rank >= rank - beta;
  const std::size_t last_axis = 2 * rank - 1;
  std::vector<BlockTerm> terms;
  for (const auto& term : expansion) {
    BlockTerm compiled{term.coefficient};
    bool conserves_spin = true;
    for (const auto& factor : term.factors) {
      std::vector<int> factor_spins;
      for (const auto axis : factor.axes) factor_spins.push_back(spins[axis]);
      const auto order = spin_block_order(factor_spins);
      if (!order) {
        conserves_spin = false;
        break;
      }
      const auto factor_rank = factor.axes.size() / 2;
      const auto& density = factor_rank == 1   ? rdms.one
                            : factor_rank == 2 ? rdms.two
                                               : three;
      BlockFactor compiled_factor{
          density[order->beta].data(),
          {},
          static_cast<std::uint8_t>(order->axes.size())};
      std::size_t last_position = order->axes.size();
      for (std::size_t i = 0; i < order->axes.size(); ++i) {
        const auto axis = factor.axes[order->axes[i]];
        compiled_factor.axes[i] = static_cast<std::uint8_t>(axis);
        if (axis == last_axis) last_position = i;
      }
      compiled.coefficient *= order->sign;
      if (last_position < order->axes.size()) {
        compiled.varying = compiled_factor;
        compiled.varying_stride =
            power(orbitals, order->axes.size() - 1 - last_position);
      } else {
        compiled.fixed[compiled.fixed_count++] = compiled_factor;
      }
    }
    if (conserves_spin) terms.push_back(compiled);
  }

  const auto factor_offset =
      [orbitals](const BlockFactor& factor,
                 const std::array<std::size_t, 2 * max_rank>& index) {
        std::size_t offset = 0;
        for (std::uint8_t i = 0; i < factor.length; ++i)
          offset = offset * orbitals + index[factor.axes[i]];
        return offset;
      };

  std::vector<double> block(power(orbitals, 2 * rank));
  const auto size = static_cast<Eigen::Index>(block.size());
  const auto rows = size / static_cast<Eigen::Index>(orbitals);
#pragma omp parallel for schedule(static) if (size >= min_parallel_work)
  for (Eigen::Index row = 0; row < rows; ++row) {
    std::array<std::size_t, 2 * max_rank> index{};
    auto rest = static_cast<std::size_t>(row);
    for (std::size_t axis = last_axis; axis-- > 0; rest /= orbitals)
      index[axis] = rest % orbitals;
    index[last_axis] = 0;
    double* dst = block.data() + static_cast<std::size_t>(row) * orbitals;
    for (const auto& term : terms) {
      double scale = term.coefficient;
      for (std::uint8_t i = 0; i < term.fixed_count; ++i)
        scale *= term.fixed[i].data[factor_offset(term.fixed[i], index)];
      if (scale == 0.0) continue;
      const double* src =
          term.varying.data + factor_offset(term.varying, index);
      const std::size_t stride = term.varying_stride;
      for (std::size_t last = 0; last < orbitals; ++last)
        dst[last] += scale * src[last * stride];
    }
  }
  return block;
}

const std::vector<CumulantTerm>& cumulant_expansion(std::size_t rank) {
  static const std::array<std::vector<CumulantTerm>, 2> expansions{
      make_cumulant_expansion(2), make_cumulant_expansion(3)};
  return expansions[rank - 2];
}

constexpr std::size_t cumulant_max_beta(std::size_t rank, bool spin_average) {
  return spin_average ? rank / 2 : rank;
}

SpinBlocks make_cumulant(const ReferenceRdms& rdms, SpinBlocks* three,
                         std::size_t orbitals, std::size_t rank,
                         bool spin_average) {
  static const SpinBlocks empty;
  const auto& expansion = cumulant_expansion(rank);
  const std::size_t max_beta = cumulant_max_beta(rank, spin_average);
  SpinBlocks blocks;
  blocks.reserve(max_beta + 1);
  for (std::size_t beta = 0; beta <= max_beta; ++beta) {
    blocks.push_back(make_cumulant_block(rdms, three ? *three : empty,
                                         expansion, orbitals, rank, beta));
    if (three) std::vector<double>{}.swap((*three)[beta]);
  }
  return blocks;
}

// Averages a density over spin rotations. The rotation-invariant spin tensors
// are spanned by the pairings P_pi that give creator k the spin of annihilator
// pi(k), so the average is the orthogonal projection onto them. Its block
// elements combine the spin-summed density at permuted annihilators, each
// signed by the parity of its permutation. Only blocks 0..max_beta are written
// back; higher blocks are released.
void average_over_spin(SpinBlocks& blocks, std::size_t orbitals,
                       std::size_t max_beta) {
  const std::size_t rank = blocks.size() - 1, side = power(orbitals, rank);
  std::vector<std::vector<std::size_t>> permutations;
  std::vector<std::size_t> permutation(rank);
  std::iota(permutation.begin(), permutation.end(), std::size_t{0});
  do permutations.push_back(permutation);
  while (std::ranges::next_permutation(permutation).found);
  const auto cycles = [rank](const std::vector<std::size_t>& map) {
    std::vector<bool> seen(rank);
    int count = 0;
    for (std::size_t k = 0; k < rank; ++k)
      for (std::size_t l = k; !seen[l]; l = map[l]) {
        count += l == k;
        seen[l] = true;
      }
    return count;
  };
  // Entry j of a permuted tuple is entry axes[j] of the tuple t.
  const auto permuted = [&](std::span<const std::size_t> axes) {
    std::vector<std::size_t> table(side);
    for (std::size_t t = 0; t < side; ++t)
      for (const auto axis : axes)
        table[t] = table[t] * orbitals +
                   t / power(orbitals, rank - 1 - axis) % orbitals;
    return table;
  };

  // <P_pi, P_rho> is 2 to the number of cycles of pi^-1 rho.
  const auto count = static_cast<Eigen::Index>(permutations.size());
  Eigen::MatrixXd gram(count, count);
  for (Eigen::Index i = 0; i < count; ++i) {
    std::vector<std::size_t> inverse(rank), product(rank);
    for (std::size_t k = 0; k < rank; ++k) inverse[permutations[i][k]] = k;
    for (Eigen::Index j = 0; j < count; ++j) {
      for (std::size_t k = 0; k < rank; ++k)
        product[k] = inverse[permutations[j][k]];
      gram(i, j) = std::ldexp(1.0, cycles(product));
    }
  }
  const Eigen::MatrixXd projection =
      gram.completeOrthogonalDecomposition().pseudoInverse();
  // Block b has alpha creators and annihilators before its b beta ones.
  Eigen::MatrixXd weights = Eigen::MatrixXd::Zero(rank + 1, count);
  for (std::size_t beta = 0; beta <= rank; ++beta)
    for (Eigen::Index i = 0; i < count; ++i) {
      bool pairs_equal_spins = true;
      for (std::size_t k = 0; k < rank; ++k)
        pairs_equal_spins =
            pairs_equal_spins &&
            (k < rank - beta) == (permutations[i][k] < rank - beta);
      if (pairs_equal_spins) weights.row(beta) += projection.row(i);
    }
  std::vector<std::vector<std::size_t>> annihilators;
  for (Eigen::Index j = 0; j < count; ++j) {
    if ((static_cast<int>(rank) - cycles(permutations[j])) % 2 != 0)
      weights.col(j) *= -1.0;
    annihilators.push_back(permuted(permutations[j]));
  }

  std::vector<double> summed(side * side, 0.0);
  const auto rows = static_cast<Eigen::Index>(side);
  [[maybe_unused]] const bool parallel =
      static_cast<Eigen::Index>(summed.size()) >= min_parallel_work;
  for (std::size_t mask = 0; mask < std::size_t{1} << rank; ++mask) {
    std::vector<int> spins(2 * rank);
    for (std::size_t k = 0; k < spins.size(); ++k)
      spins[k] = static_cast<int>(mask >> (k % rank) & 1);
    const auto order = *spin_block_order(spins);
    const auto table = permuted(std::span(order.axes).first(rank));
    const auto& block = blocks[order.beta];
#pragma omp parallel for schedule(static) if (parallel)
    for (Eigen::Index row = 0; row < rows; ++row) {
      const std::size_t c = row, offset = table[c] * side;
      for (std::size_t a = 0; a < side; ++a)
        summed[c * side + a] += order.sign * block[offset + table[a]];
    }
  }
  blocks.resize(max_beta + 1);
  for (std::size_t beta = 0; beta <= max_beta; ++beta) {
    auto& block = blocks[beta];
#pragma omp parallel for schedule(static) if (parallel)
    for (Eigen::Index row = 0; row < rows; ++row) {
      const std::size_t c = row;
      for (std::size_t a = 0; a < side; ++a) {
        double value = 0.0;
        for (Eigen::Index j = 0; j < count; ++j)
          value += weights(beta, j) * summed[c * side + annihilators[j][a]];
        block[c * side + a] = value;
      }
    }
  }
}

}  // namespace

std::optional<SpinBlockOrder> spin_block_order(const std::vector<int>& spins) {
  const std::size_t rank = spins.size() / 2;
  SpinBlockOrder order{0, {}, 1.0};
  std::array<std::size_t, 2> betas{};
  for (std::size_t side = 0; side < 2; ++side) {
    for (const int spin : {0, 1})
      for (std::size_t i = side * rank; i < (side + 1) * rank; ++i)
        if (spins[i] == spin) order.axes.push_back(i);
    for (std::size_t i = side * rank; i < (side + 1) * rank; ++i) {
      if (spins[i] == 1)
        ++betas[side];
      else if (betas[side] % 2 == 1)
        order.sign = -order.sign;
    }
  }
  if (betas[0] != betas[1]) return std::nullopt;
  order.beta = betas[0];
  return order;
}

MappedReference remap_reference(const data::StateVectorContainer& state,
                                const std::vector<std::size_t>& active,
                                const std::vector<std::size_t>& target,
                                const std::vector<std::size_t>& embedded_core) {
  if (state.get_type() != data::WavefunctionType::SelfDual) {
    throw std::invalid_argument(
        "Reference remapping requires a self-dual reference.");
  }

  const auto& coefficient_variant = state.get_coefficients();
  const auto* coefficients = std::get_if<Eigen::VectorXd>(&coefficient_variant);
  if (coefficients == nullptr) {
    throw std::invalid_argument(
        "Reference remapping requires real CI coefficients.");
  }
  const double norm_squared = coefficients->squaredNorm();
  if (!std::isfinite(norm_squared) ||
      std::abs(norm_squared - 1.0) > normalization_tolerance) {
    throw std::invalid_argument(
        "Reference remapping requires normalized CI coefficients.");
  }

  // Position of each reference orbital in `target`, or -1 if it is dropped.
  const std::size_t words = (target.size() + 63) / 64;
  std::vector<int> position(active.size(), -1);
  for (std::size_t r = 0; r < active.size(); ++r) {
    const auto it = std::ranges::lower_bound(target, active[r]);
    if (it != target.end() && *it == active[r])
      position[r] = static_cast<int>(it - target.begin());
  }
  constexpr std::uint8_t unset = 255, varying = 4;
  std::vector<std::uint8_t> occupation(active.size(), unset);
  MappedReference result{target.size(), {}, {}, {}};
  const auto& configurations = state.get_active_determinants();
  std::size_t alpha_count = 0, beta_count = 0;
  for (std::size_t k = 0; k < configurations.size(); ++k) {
    const auto& configuration = configurations[k];
    if (configuration.bits_per_mode() != 2) {
      throw std::invalid_argument(
          "Reference remapping requires spin-1/2 determinants.");
    }
    const double coefficient = (*coefficients)[static_cast<Eigen::Index>(k)];
    if (coefficient == 0.0) continue;
    SpinString alpha(words, 0), beta(words, 0);
    std::size_t n_alpha = 0, n_beta = 0;
    for (std::size_t r = 0; r < active.size(); ++r) {
      const std::uint8_t mode = configuration.get_mode_state(r);
      n_alpha += mode & 1;
      n_beta += mode >> 1;
      if (position[r] >= 0) {
        const auto pos = static_cast<std::size_t>(position[r]);
        alpha[pos >> 6] |= static_cast<std::uint64_t>(mode & 1u) << (pos & 63);
        beta[pos >> 6] |= static_cast<std::uint64_t>(mode >> 1u) << (pos & 63);
      } else if (occupation[r] == unset) {
        occupation[r] = mode;
      } else if (occupation[r] != mode) {
        occupation[r] = varying;
      }
    }
    if (result.determinants.empty()) {
      alpha_count = n_alpha;
      beta_count = n_beta;
    } else if (n_alpha != alpha_count || n_beta != beta_count) {
      throw std::invalid_argument(
          "Reference remapping requires fixed alpha and beta electron "
          "counts.");
    }
    result.determinants.emplace_back(std::move(alpha), std::move(beta));
    result.coefficients.push_back(coefficient);
  }
  for (std::size_t r = 0; r < active.size(); ++r) {
    if (position[r] >= 0) continue;
    if (occupation[r] != 0 && occupation[r] != 3) {
      throw std::invalid_argument(
          "Reference orbital " + std::to_string(active[r]) +
          " is correlated or singly occupied and cannot be folded.");
    }
    if (occupation[r] == 3) result.folded_core.push_back(active[r]);
  }

  std::vector<std::size_t> order(result.determinants.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::sort(order, [&](std::size_t lhs, std::size_t rhs) {
    return result.determinants[lhs] < result.determinants[rhs];
  });
  if (std::ranges::adjacent_find(order, [&](std::size_t lhs, std::size_t rhs) {
        return result.determinants[lhs] == result.determinants[rhs];
      }) != order.end()) {
    throw std::invalid_argument(
        "Reference remapping requires a reference without duplicate "
        "determinants.");
  }

  // Moving doubly occupied orbitals between core and active permutes them past
  // occupied orbitals of lower MO index in each spin string.
  std::vector<std::size_t> moved = embedded_core;
  moved.insert(moved.end(), result.folded_core.begin(),
               result.folded_core.end());
  std::ranges::sort(moved);
  SpinString parity(words, 0), core(words, 0);
  for (std::size_t q = 0; q < target.size(); ++q)
    if ((moved.end() - std::ranges::upper_bound(moved, target[q])) % 2 == 1)
      parity[q >> 6] |= std::uint64_t{1} << (q & 63);
  for (const auto orbital : embedded_core) {
    const auto pos = static_cast<std::size_t>(
        std::ranges::lower_bound(target, orbital) - target.begin());
    core[pos >> 6] |= std::uint64_t{1} << (pos & 63);
  }
  for (std::size_t k = 0; k < result.determinants.size(); ++k) {
    auto& [alpha, beta] = result.determinants[k];
    int swaps = 0;
    for (std::size_t w = 0; w < words; ++w) {
      swaps += std::popcount(alpha[w] & parity[w]) +
               std::popcount(beta[w] & parity[w]);
      alpha[w] |= core[w];
      beta[w] |= core[w];
    }
    if (swaps % 2 == 1) result.coefficients[k] = -result.coefficients[k];
  }
  return result;
}

namespace {

Expansion build_expansion(const MappedReference& mapped) {
  Expansion expansion;
  for (const auto& [alpha, beta] : mapped.determinants) {
    expansion.strings[0].push_back(alpha);
    expansion.strings[1].push_back(beta);
  }
  for (auto& strings : expansion.strings) {
    std::sort(strings.begin(), strings.end());
    strings.erase(std::unique(strings.begin(), strings.end()), strings.end());
  }
  const auto position = [](const std::vector<SpinString>& strings,
                           const SpinString& string) -> std::size_t {
    return static_cast<std::size_t>(
        std::lower_bound(strings.begin(), strings.end(), string) -
        strings.begin());
  };
  struct Triplet {
    std::size_t alpha, beta;
    double coefficient;
  };
  std::vector<Triplet> triplets;
  triplets.reserve(mapped.determinants.size());
  for (std::size_t k = 0; k < mapped.determinants.size(); ++k) {
    triplets.push_back(
        {position(expansion.strings[0], mapped.determinants[k].first),
         position(expansion.strings[1], mapped.determinants[k].second),
         mapped.coefficients[k]});
  }
  std::sort(triplets.begin(), triplets.end(),
            [](const Triplet& lhs, const Triplet& rhs) {
              return std::tie(lhs.alpha, lhs.beta) <
                     std::tie(rhs.alpha, rhs.beta);
            });
  expansion.row_offsets.assign(expansion.strings[0].size() + 1, 0);
  expansion.entries.reserve(triplets.size());
  for (const auto& t : triplets) {
    ++expansion.row_offsets[t.alpha + 1];
    expansion.entries.push_back({t.beta, t.coefficient});
  }
  std::partial_sum(expansion.row_offsets.begin(), expansion.row_offsets.end(),
                   expansion.row_offsets.begin());
  return expansion;
}

}  // namespace

SpinBlocks reference_one_rdm(const MappedReference& mapped) {
  return make_rdm(build_expansion(mapped), mapped.orbitals, 1);
}

ReferenceRdms prepare_reference_rdms(const MappedReference& mapped,
                                     bool spin_average,
                                     bool include_three_body_cumulant) {
  const Expansion expansion = build_expansion(mapped);
  ReferenceRdms result;
  result.one = make_rdm(expansion, mapped.orbitals, 1);
  result.two = make_rdm(expansion, mapped.orbitals, 2);
  const auto [alpha, beta] = mapped.determinants.front();
  const bool determinant = mapped.coefficients.size() == 1;
  if (determinant && (!spin_average || alpha == beta)) return result;
  if (determinant || !include_three_body_cumulant) {
    // Averaged over spin rotations, a determinant's 1-RDM is linear in the
    // spin axis, so its three-body cumulant, an odd moment, vanishes.
    if (spin_average) {
      average_over_spin(result.one, mapped.orbitals, 1);
      average_over_spin(result.two, mapped.orbitals, 2);
    }
    result.two_cumulant =
        make_cumulant(result, nullptr, mapped.orbitals, 2, spin_average);
    return result;
  }
  auto three = make_rdm(expansion, mapped.orbitals, 3);
  if (spin_average) {
    average_over_spin(result.one, mapped.orbitals, 1);
    average_over_spin(result.two, mapped.orbitals, 2);
    average_over_spin(three, mapped.orbitals, cumulant_max_beta(3, true));
  }
  result.two_cumulant =
      make_cumulant(result, nullptr, mapped.orbitals, 2, spin_average);
  result.three_cumulant =
      make_cumulant(result, &three, mapped.orbitals, 3, spin_average);
  return result;
}

}  // namespace qdk::chemistry::algorithms::microsoft::reference_rdms
