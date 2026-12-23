// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "sequant_evaluation.hpp"

#include <btas/btas.h>
#include <qdk/chemistry/scf/util/blas_threads.h>

#include <SeQuant/core/binary_node.hpp>
#include <SeQuant/core/context.hpp>
#include <SeQuant/core/eval/backends/btas/eval_expr.hpp>
#include <SeQuant/core/eval/backends/btas/result.hpp>
#include <SeQuant/core/eval/eval.hpp>
#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/expressions/result_expr.hpp>
#include <SeQuant/core/expressions/tensor.hpp>
#include <SeQuant/core/expressions/variable.hpp>
#include <SeQuant/core/op.hpp>
#include <SeQuant/core/optimize/optimize.hpp>
#include <SeQuant/core/utility/indices.hpp>
#include <SeQuant/core/utility/permutation.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <SeQuant/domain/mbpt/spin.hpp>
#include <algorithm>
#include <atomic>
#include <compare>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <range/v3/range/conversion.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qdk::chemistry::algorithms::microsoft::sequant_evaluation {

using utils::index4;
using utils::tensor_size;

namespace {

using namespace sequant;
using BTensor = btas::Tensor<double>;
using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr std::size_t terms_ahead_per_worker = 4;

const Context& evaluation_context() {
  static const Context context(
      {.index_basis_registry_shared_ptr =
           mbpt::make_min_sr_spaces(mbpt::SpinConvention::Default),
       .vacuum = Vacuum::SingleProduct});
  return context;
}

enum class Space : std::uint8_t { occupied, virtuals, general };

/// Orbital range of one tensor slot; residual slots are limited to the target.
struct Slot {
  Space space = Space::general;
  int spin = 0;
  bool residual = false;
  auto operator<=>(const Slot&) const = default;
};

Slot slot(const Index& resolved, bool residual) {
  const auto spin = mbpt::to_spin(resolved.space().qns());
  if (spin != mbpt::Spin::alpha && spin != mbpt::Spin::beta)
    throw std::logic_error(
        "SeQuant evaluation requires spin-resolved indices.");
  const auto space = [&] {
    switch (resolved.space().base_key().front()) {
      case L'i':
        return Space::occupied;
      case L'a':
        return Space::virtuals;
      case L'p':
        return Space::general;
      default:
        throw std::invalid_argument(
            "SeQuant evaluation supports only the i, a and p index spaces.");
    }
  }();
  return {space, spin == mbpt::Spin::beta ? 1 : 0, residual};
}

/// Spin orbitals of each slot, and the output positions of residual slots.
class IndexRanges {
 public:
  explicit IndexRanges(const SpinOrbitalSpace& space) {
    std::unordered_set<std::size_t> listed;
    for (const auto* lists : {&space.occupied, &space.virtuals})
      for (const auto& orbitals : *lists)
        for (const auto orbital : orbitals)
          if (!listed.insert(orbital).second)
            throw std::invalid_argument(
                "SeQuant evaluation requires each spin orbital in exactly one "
                "occupied or virtual list.");
    std::unordered_map<std::size_t, std::size_t> position;
    for (std::size_t i = 0; i < space.target.size(); ++i)
      if (!listed.contains(space.target[i]) ||
          !position.emplace(space.target[i], i).second)
        throw std::invalid_argument(
            "SeQuant evaluation requires distinct target spin orbitals from "
            "the occupied and virtual lists.");
    for (int spin = 0; spin < 2; ++spin) {
      _all[0][spin] = space.occupied[spin];
      _all[1][spin] = space.virtuals[spin];
      _all[2][spin] = space.occupied[spin];
      _all[2][spin].insert(_all[2][spin].end(), space.virtuals[spin].begin(),
                           space.virtuals[spin].end());
      for (std::size_t kind = 0; kind < 3; ++kind)
        for (const auto orbital : _all[kind][spin])
          if (const auto found = position.find(orbital);
              found != position.end()) {
            _target[kind][spin].push_back(orbital);
            _positions[kind][spin].push_back(found->second);
          }
    }
  }

  const std::vector<std::size_t>& orbitals(const Slot& slot) const {
    const auto kind = static_cast<std::size_t>(slot.space);
    return slot.residual ? _target[kind][slot.spin] : _all[kind][slot.spin];
  }

  const std::vector<std::size_t>& positions(const Slot& slot) const {
    return _positions[static_cast<std::size_t>(slot.space)][slot.spin];
  }

 private:
  std::array<std::array<std::vector<std::size_t>, 2>, 3> _all, _target,
      _positions;
};

struct LeafKey {
  std::wstring label;
  std::vector<Slot> slots;
  auto operator<=>(const LeafKey&) const = default;
};

using TermLeaves = std::map<LeafKey, ResultPtr>;

/// One spin assignment of a term: its plan in PreparedContraction::plans, its
/// spin-summation multiplicity and the spin-resolved version of each index.
struct SpinAssignment {
  std::size_t plan_index, multiplicity;
  container::map<Index, Index> indices;
};

/// A term ready for evaluation: residual indices, result layout, one plan per
/// set of index extents, and the spin assignments to sum.
struct PreparedContraction {
  container::svector<Index> free;
  container::svector<long> target;
  std::vector<EvalNodeBTAS> plans;
  std::vector<SpinAssignment> assignments;
};

bool is_free(const Index& index, const container::svector<Index>& free) {
  return std::find(free.begin(), free.end(), index) != free.end();
}

LeafKey leaf_key(const EvalExprBTAS& leaf, const SpinAssignment& assignment,
                 const container::svector<Index>& free) {
  const auto& tensor = leaf.expr()->as<Tensor>();
  LeafKey key{std::wstring(tensor.label()), {}};
  for (const auto& index : tensor.const_braket_indices())
    key.slots.push_back(
        slot(assignment.indices.at(index), is_free(index, free)));
  return key;
}

/// Leaf blocks of one spin assignment, for sequant::evaluate.
class AssignmentLeaves {
 public:
  AssignmentLeaves(const TermLeaves& leaves, const SpinAssignment& assignment,
                   const container::svector<Index>& free)
      : _leaves(leaves), _assignment(assignment), _free(free) {}

  ResultPtr operator()(sequant::meta::can_evaluate auto const& node) const {
    if (node->result_type() != ResultType::Tensor)
      return eval_result<ResultScalar<double>>(
          node->as_constant().template value<double>());
    const auto& block = _leaves.at(leaf_key(*node, _assignment, _free));
    // Canonicalization can permute antisymmetric leaf slots.
    return node->canon_phase() == -1 ? block->mult_by_phase(-1) : block;
  }

 private:
  const TermLeaves& _leaves;
  const SpinAssignment& _assignment;
  const container::svector<Index>& _free;
};

/// Leaf blocks shared by all workers. Each block is built on first use, by all
/// workers that request it before it is complete.
class LeafStore {
 public:
  LeafStore(const IndexRanges& index_ranges, const LeafElement& element)
      : _index_ranges(index_ranges), _element(element) {}

  ResultPtr block(const LeafKey& key) {
    Entry* entry = nullptr;
    {
      const std::lock_guard lock(_mutex);
      entry = &_entries[key];
    }
    {
      const std::lock_guard lock(entry->mutex);
      if (!entry->allocated) {
        entry->allocated = true;
        try {
          allocate(*entry, key);
        } catch (...) {
          entry->failure = std::current_exception();
          entry->done = true;
        }
      }
    }
    for (auto slice = entry->next++; slice < entry->slices;
         slice = entry->next++) {
      try {
        fill(*entry, key.label, slice);
      } catch (...) {
        const std::lock_guard lock(entry->mutex);
        if (!entry->failure) entry->failure = std::current_exception();
      }
      if (++entry->filled == entry->slices) finish(*entry);
    }
    std::unique_lock lock(entry->mutex);
    entry->complete.wait(lock, [&] { return entry->done; });
    if (entry->failure) std::rethrow_exception(entry->failure);
    return entry->block;
  }

 private:
  /// A block filled in slices over the first half of its slots.
  struct Entry {
    std::vector<const std::vector<std::size_t>*> axes;
    BTensor values;
    std::size_t slices = 0;
    std::atomic<std::size_t> next = 0, filled = 0;
    std::mutex mutex;
    std::condition_variable complete;
    bool allocated = false, done = false;
    ResultPtr block;
    std::exception_ptr failure;
  };

  void allocate(Entry& entry, const LeafKey& key) const {
    std::vector<const std::vector<std::size_t>*> axes;
    std::vector<std::size_t> extents;
    for (const auto& slot : key.slots) {
      axes.push_back(&_index_ranges.orbitals(slot));
      extents.push_back(axes.back()->size());
    }
    tensor_size(extents);
    entry.values = BTensor{btas::Range{extents}};
    entry.slices = tensor_size(std::span(extents).first(extents.size() / 2));
    entry.axes = std::move(axes);
  }

  void fill(Entry& entry, std::wstring_view label, std::size_t slice) const {
    const auto rank = entry.axes.size(), lead = rank / 2;
    const auto size = entry.values.size() / entry.slices;
    std::vector<std::size_t> position(rank, 0), orbitals(rank);
    for (std::size_t axis = lead, rest = slice; axis-- > 0;
         rest /= entry.axes[axis]->size())
      position[axis] = rest % entry.axes[axis]->size();
    auto* values = entry.values.data() + slice * size;
    for (std::size_t flat = 0; flat < size; ++flat) {
      for (std::size_t axis = 0; axis < rank; ++axis)
        orbitals[axis] = (*entry.axes[axis])[position[axis]];
      values[flat] = _element(label, orbitals);
      for (std::size_t axis = rank; axis-- > lead;) {
        if (++position[axis] < entry.axes[axis]->size()) break;
        position[axis] = 0;
      }
    }
  }

  static void finish(Entry& entry) {
    const std::lock_guard lock(entry.mutex);
    if (!entry.failure)
      entry.block =
          eval_result<ResultTensorBTAS<BTensor>>(std::move(entry.values));
    entry.done = true;
    entry.complete.notify_all();
  }

  const IndexRanges& _index_ranges;
  const LeafElement& _element;
  std::mutex _mutex;
  std::map<LeafKey, Entry> _entries;
};

/// The tensor factors of a term and the indices of its normal operator,
/// creators first.
std::pair<ExprPtr, container::svector<Index>> split_term(
    const ExprPtr& source) {
  const auto term = source->clone();
  ExprPtr coefficient = ex<Product>(1, ExprPtrList{});
  container::svector<Index> free;
  auto visit = [&](const ExprPtr& factor) {
    if (factor.is<FNOperator>()) {
      const auto& op = factor.as<FNOperator>();
      if (!free.empty() || op.ncreators() != op.nannihilators() ||
          op.ncreators() > 2)
        throw std::invalid_argument(
            "SeQuant evaluation supports one number-conserving normal operator "
            "of rank at most two per term.");
      for (const auto& creator : op.creators()) free.push_back(creator.index());
      for (const auto& annihilator : op.annihilators())
        free.push_back(annihilator.index());
    } else if (factor.is<Tensor>() || factor.is<Constant>())
      coefficient.as<Product>().append(1, factor, Product::Flatten::No);
    else
      throw std::invalid_argument(
          "SeQuant evaluation supports only tensor and constant factors "
          "besides the normal operator.");
  };
  if (term.is<Product>()) {
    coefficient = ex<Product>(term.as<Product>().scalar(), ExprPtrList{});
    for (const auto& factor : term.as<Product>().factors()) visit(factor);
  } else
    visit(term);
  return {coefficient, free};
}

/// Indices of a coefficient with, per tensor, the bra-minus-ket count of each
/// index, and the groups of interchangeable indices.
struct IndexGraph {
  std::vector<Index> indices;
  container::map<Index, std::size_t> positions;
  std::vector<std::vector<int>> conservation;
  std::vector<std::vector<std::size_t>> equivalent;
  std::vector<std::size_t> previous;
};

IndexGraph index_graph(const ExprPtr& coefficient,
                       const container::svector<Index>& free) {
  constexpr auto index_occurrence_error =
      "SeQuant evaluation requires each index once in each of two tensors, or "
      "once in a tensor and once in the normal operator.";
  IndexGraph graph;
  const auto used = get_used_indices<container::set<Index>>(coefficient);
  graph.indices.assign(used.begin(), used.end());
  for (std::size_t i = 0; i < graph.indices.size(); ++i)
    graph.positions.emplace(graph.indices[i], i);
  using Endpoint = std::pair<std::size_t, int>;
  std::vector<std::vector<Endpoint>> endpoints(graph.indices.size());
  std::vector<Symmetry> symmetries;
  for (const auto& factor : coefficient.as<Product>().factors()) {
    if (!factor.is<Tensor>()) continue;
    const auto& tensor = factor.as<Tensor>();
    const auto ordinal = symmetries.size();
    symmetries.push_back(tensor.symmetry());
    std::vector<int> row(graph.indices.size(), 0);
    for (const auto& index : tensor.bra()) {
      ++row[graph.positions.at(index)];
      endpoints[graph.positions.at(index)].emplace_back(ordinal, 0);
    }
    for (const auto& index : tensor.ket()) {
      --row[graph.positions.at(index)];
      endpoints[graph.positions.at(index)].emplace_back(ordinal, 1);
    }
    for (const auto& index : tensor.aux())
      endpoints[graph.positions.at(index)].emplace_back(ordinal, 2);
    graph.conservation.push_back(std::move(row));
  }
  for (std::size_t i = 0; i < graph.indices.size(); ++i) {
    const auto& edge = endpoints[i];
    const std::size_t tensors = is_free(graph.indices[i], free) ? 1 : 2;
    if (edge.size() != tensors ||
        (tensors == 2 && edge[0].first == edge[1].first))
      throw std::invalid_argument(index_occurrence_error);
  }
  for (const auto& index : free)
    if (graph.positions.find(index) == graph.positions.end() ||
        std::count(free.begin(), free.end(), index) != 1)
      throw std::invalid_argument(index_occurrence_error);
  graph.previous.assign(graph.indices.size(), graph.indices.size());
  for (std::size_t i = 0; i < graph.indices.size(); ++i) {
    const auto& edge = endpoints[i];
    if (is_free(graph.indices[i], free) ||
        graph.indices[i].has_proto_indices() || edge[0].second == 2 ||
        edge[1].second == 2)
      continue;
    const auto symmetry = symmetries[edge[0].first];
    if ((symmetry != Symmetry::Antisymm && symmetry != Symmetry::Symm) ||
        symmetry != symmetries[edge[1].first])
      continue;
    auto group =
        std::find_if(graph.equivalent.begin(), graph.equivalent.end(),
                     [&](const auto& candidate) {
                       return graph.indices[candidate.front()].space() ==
                                  graph.indices[i].space() &&
                              endpoints[candidate.front()] == edge;
                     });
    if (group == graph.equivalent.end())
      graph.equivalent.push_back({i});
    else {
      graph.previous[i] = group->back();
      group->push_back(i);
    }
  }
  return graph;
}

/// Calls visit(spins) with each spin-conserving assignment (0 alpha, 1 beta),
/// listing interchangeable indices in nondecreasing spin order only.
template <typename Visit>
void enumerate_spins(const IndexGraph& graph, Visit&& visit) {
  std::vector<int> spins(graph.indices.size(), 0);
  auto next_index = [&](auto&& self, std::size_t next) -> void {
    for (const auto& row : graph.conservation) {
      int balance = 0, lower = 0, upper = 0;
      for (std::size_t i = 0; i < row.size(); ++i) {
        if (i < next)
          balance += row[i] * spins[i];
        else if (row[i] < 0)
          lower += row[i];
        else
          upper += row[i];
      }
      if (balance + lower > 0 || balance + upper < 0) return;
    }
    if (next == graph.indices.size()) {
      visit(spins);
      return;
    }
    for (int spin : {0, 1}) {
      if (graph.previous[next] != graph.indices.size() &&
          spin < spins[graph.previous[next]])
        continue;
      spins[next] = spin;
      self(self, next + 1);
    }
  };
  next_index(next_index, 0);
}

std::size_t multiplicity(const IndexGraph& graph,
                         const std::vector<int>& spins) {
  // Parallel equivalent edges contribute two cancelling permutation signs.
  std::size_t result = 1;
  for (const auto& group : graph.equivalent) {
    std::size_t beta = 0, choices = 1;
    for (const auto i : group) beta += spins[i];
    for (std::size_t k = 1; k <= beta; ++k)
      choices = choices * (group.size() - beta + k) / k;
    result *= choices;
  }
  return result;
}

EvalNodeBTAS plan(const ExprPtr& coefficient,
                  const container::svector<Index>& free,
                  const IndexGraph& graph,
                  const std::vector<std::size_t>& extents) {
  OptimizeOptions options;
  options.idx_to_extent = [&](const Index& index) {
    return extents[graph.positions.at(index)];
  };
  const auto optimized = sequant::optimize(coefficient, options);
  if (free.empty())
    return binarize<EvalExprBTAS>(ResultExpr(Variable(L"E"), optimized));
  const auto rank = free.size() / 2;
  const Tensor result(
      L"R", bra(container::svector<Index>(free.begin(), free.begin() + rank)),
      ket(container::svector<Index>(free.begin() + rank, free.end())),
      Symmetry::Nonsymm);
  return binarize<EvalExprBTAS>(ResultExpr(result, optimized));
}

PreparedContraction prepare(const ExprPtr& term,
                            const IndexRanges& index_ranges) {
  PreparedContraction result;
  ExprPtr coefficient;
  std::tie(coefficient, result.free) = split_term(term);
  result.target = EvalExprBTAS::index_hash(result.free) |
                  ranges::to<container::svector<long>>;
  const auto graph = index_graph(coefficient, result.free);
  std::vector<std::array<Index, 2>> spin_indices;
  for (const auto& index : graph.indices)
    spin_indices.push_back(
        {mbpt::make_spinalpha(index), mbpt::make_spinbeta(index)});
  std::map<std::vector<std::size_t>, std::size_t> plans;
  enumerate_spins(graph, [&](const std::vector<int>& spins) {
    container::map<Index, Index> resolved;
    std::vector<std::size_t> extents;
    for (std::size_t i = 0; i < graph.indices.size(); ++i) {
      const auto& index = spin_indices[i][spins[i]];
      resolved.emplace(graph.indices[i], index);
      extents.push_back(
          index_ranges
              .orbitals(slot(index, is_free(graph.indices[i], result.free)))
              .size());
      if (extents.back() == 0) return;
    }
    auto found = plans.find(extents);
    if (found == plans.end()) {
      found = plans.emplace(extents, result.plans.size()).first;
      result.plans.push_back(plan(coefficient, result.free, graph, extents));
    }
    result.assignments.push_back(
        {found->second, multiplicity(graph, spins), std::move(resolved)});
  });
  return result;
}

std::vector<Slot> residual_slots(const PreparedContraction& term,
                                 const SpinAssignment& assignment) {
  std::vector<Slot> slots;
  for (const auto& index : term.free)
    slots.push_back(slot(assignment.indices.at(index), true));
  return slots;
}

/// Weighted sum of a term's spin assignments: a scalar, or one block per
/// residual spin pattern.
struct TermResult {
  double scalar = 0.0;
  std::vector<std::pair<std::vector<Slot>, BTensor>> blocks;
};

TermResult evaluate_term(const PreparedContraction& term,
                         const TermLeaves& blocks) {
  TermResult result;
  for (const auto& assignment : term.assignments) {
    const AssignmentLeaves leaves(blocks, assignment, term.free);
    const auto& node = term.plans[assignment.plan_index];
    const auto weight = static_cast<double>(assignment.multiplicity);
    if (term.free.empty()) {
      result.scalar += weight * sequant::evaluate(node, leaves)->get<double>();
      continue;
    }
    auto slots = residual_slots(term, assignment);
    const auto value = sequant::evaluate(node, term.target, leaves);
    const auto& block = value->get<BTensor>();
    auto found =
        std::find_if(result.blocks.begin(), result.blocks.end(),
                     [&](const auto& entry) { return entry.first == slots; });
    if (found == result.blocks.end()) {
      result.blocks.emplace_back(std::move(slots), block);
      for (std::size_t i = 0; i < block.size(); ++i)
        result.blocks.back().second.data()[i] *= weight;
      continue;
    }
    for (std::size_t i = 0; i < block.size(); ++i)
      found->second.data()[i] += weight * block.data()[i];
  }
  return result;
}

/// Adds `weight` times the row-major block `values` to `target`, element
/// (i_0, ..., i_k) at offsets[0][i_0] + ... + offsets[k][i_k].
void scatter_add(const double* values, double* target, double weight,
                 const std::vector<std::vector<std::size_t>>& offsets) {
  const auto add = [&](const auto& self, std::size_t axis,
                       std::size_t base) -> void {
    if (axis + 1 == offsets.size()) {
      for (const auto offset : offsets[axis])
        target[base + offset] += weight * *values++;
      return;
    }
    for (const auto offset : offsets[axis]) self(self, axis + 1, base + offset);
  };
  add(add, 0, 0);
}

void accumulate(const TermResult& result, const IndexRanges& index_ranges,
                std::size_t n, NormalOrderedOperator& total) {
  total.scalar += result.scalar;
  for (const auto& [slots, block] : result.blocks) {
    auto& target = slots.size() == 2 ? total.one_body : total.two_body;
    std::vector<std::vector<std::size_t>> offsets(slots.size());
    for (std::size_t axis = slots.size(), stride = 1; axis-- > 0; stride *= n)
      for (const auto position : index_ranges.positions(slots[axis]))
        offsets[axis].push_back(position * stride);
    scatter_add(block.data(), target.data(), 1.0, offsets);
  }
}

/// The blocks of a term's leaves, from the shared store.
TermLeaves leaves_of(const PreparedContraction& term, LeafStore& store) {
  TermLeaves leaves;
  for (const auto& assignment : term.assignments)
    term.plans[assignment.plan_index].visit_leaf([&](const EvalNodeBTAS& node) {
      if (node->result_type() != ResultType::Tensor) return;
      auto key = leaf_key(*node, assignment, term.free);
      if (leaves.contains(key)) return;
      auto block = store.block(key);
      leaves.emplace(std::move(key), std::move(block));
    });
  return leaves;
}

/// Hands out term indices in order and adds finished terms in the same order,
/// with at most `lookahead` terms handed out but not yet added.
template <typename Result>
class OrderedReduction {
 public:
  using Add = std::function<void(Result)>;

  OrderedReduction(std::size_t count, std::size_t lookahead, Add add)
      : _count(count), _lookahead(lookahead), _add(std::move(add)) {}

  std::optional<std::size_t> take() {
    std::unique_lock lock(_mutex);
    _progress.wait(lock, [&] {
      return _failed || _next == _count || _next < _added + _lookahead;
    });
    if (_failed || _next == _count) return std::nullopt;
    return _next++;
  }

  void submit(std::size_t index, Result result) {
    std::unique_lock lock(_mutex);
    _finished.emplace(index, std::move(result));
    if (_adding) return;
    _adding = true;
    // Term-order reduction is identical for serial and parallel evaluation.
    while (!_failed && !_finished.empty() &&
           _finished.begin()->first == _added) {
      auto next = std::move(_finished.begin()->second);
      _finished.erase(_finished.begin());
      lock.unlock();
      _add(std::move(next));
      lock.lock();
      ++_added;
      _progress.notify_all();
    }
    _adding = false;
  }

  void fail() {
    {
      const std::lock_guard lock(_mutex);
      _failed = true;
    }
    _progress.notify_all();
  }

 private:
  const std::size_t _count, _lookahead;
  const Add _add;
  std::mutex _mutex;
  std::condition_variable _progress;
  std::map<std::size_t, Result> _finished;
  std::size_t _next = 0, _added = 0;
  bool _adding = false, _failed = false;
};

/// Calls work(index), possibly concurrently, for every index below `count`
/// under `context` and passes the results to `add` in index order, with at
/// most `max_lookahead` of them pending; rethrows the first exception.
template <typename Result, typename Work>
void run_ordered(std::size_t count, std::size_t max_lookahead,
                 const Context& context, const Work& work,
                 typename OrderedReduction<Result>::Add add) {
  std::size_t workers = 1;
#ifdef _OPENMP
  workers = static_cast<std::size_t>(omp_get_max_threads());
#endif
  workers = std::max<std::size_t>(1, std::min(workers, count));
  const scf::util::ScopedBlasThreads blas_threads;
  OrderedReduction<Result> reduction(
      count, std::min(max_lookahead, terms_ahead_per_worker * workers),
      std::move(add));
  std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel if (workers > 1) num_threads(workers)
#endif
  {
    const auto scope = set_scoped_default_context(context);
    try {
      while (const auto index = reduction.take())
        reduction.submit(*index, work(*index));
    } catch (...) {
      reduction.fail();
#ifdef _OPENMP
#pragma omp critical(sequant_evaluation_failure)
#endif
      {
        if (!failure) failure = std::current_exception();
      }
    }
  }
  if (failure) std::rethrow_exception(failure);
}

}  // namespace

NormalOrderedOperator evaluate(const sequant::ExprPtr& expression,
                               const SpinOrbitalSpace& space,
                               const LeafElement& leaf) {
  const IndexRanges index_ranges(space);
  const auto n = space.target.size();
  NormalOrderedOperator total{
      0.0, std::vector<double>(tensor_size({n, n}), 0.0),
      std::vector<double>(tensor_size({n, n, n, n}), 0.0)};
  std::vector<sequant::ExprPtr> terms;
  if (expression.is<sequant::Sum>()) {
    for (const auto& term : expression.as<sequant::Sum>().summands())
      terms.push_back(term);
  } else
    terms.push_back(expression);
  LeafStore store(index_ranges, leaf);
  run_ordered<TermResult>(
      terms.size(), std::numeric_limits<std::size_t>::max(),
      evaluation_context(),
      [&](std::size_t index) {
        const auto term = prepare(terms[index], index_ranges);
        return evaluate_term(term, leaves_of(term, store));
      },
      [&](const TermResult& result) {
        accumulate(result, index_ranges, n, total);
      });
  return total;
}

namespace {

constexpr std::size_t lookahead_element_budget = std::size_t{1} << 25;

struct BlockedSlot {
  std::wstring space;
  int spin = 0;
  auto operator<=>(const BlockedSlot&) const = default;
};

struct BlockedLeafKey {
  std::wstring label;
  std::vector<BlockedSlot> slots;
  auto operator<=>(const BlockedLeafKey&) const = default;
};

struct BlockedAssignment {
  std::size_t plan_index = 0;
  double weight = 1.0;
  std::vector<int> spins;
};

struct BlockedPlan {
  EvalNodeBTAS tree;
  std::vector<std::size_t> free_of_canon;
};

struct PreparedBlockedTerm {
  container::svector<Index> free;
  IndexGraph graph;
  std::vector<BlockedPlan> plans;
  std::vector<BlockedAssignment> assignments;
};

struct BlockedItemResult {
  std::size_t term_index = 0, assignment_index = 0;
  double scalar = 0.0;
  ResultPtr tensor;
};

std::wstring base_space(const Index& index) {
  return std::wstring(index.space().base_key());
}

std::size_t space_extent(const SpaceExtents& extents, const std::wstring& space,
                         int spin) {
  const auto found = extents.find(space);
  if (found == extents.end())
    throw std::invalid_argument(
        "Expression index space is missing from extents.");
  return found->second[spin];
}

std::pair<std::vector<std::size_t>, int> sort_slots(
    const std::vector<BlockedSlot>& slots, bool track_parity) {
  std::vector<std::size_t> perm(slots.size());
  std::iota(perm.begin(), perm.end(), std::size_t{0});
  std::stable_sort(perm.begin(), perm.end(), [&](std::size_t i, std::size_t j) {
    return slots[i] < slots[j];
  });
  const int sign =
      track_parity ? permutation_parity(std::span(perm), /*restore=*/true) : 1;
  return {std::move(perm), sign};
}

std::tuple<std::vector<std::size_t>, std::vector<std::size_t>, int>
canonicalize_leaf(const Tensor& tensor, const std::vector<int>& spins,
                  const IndexGraph& graph, bool spin_free) {
  const auto make_slots = [&](const auto& indices) {
    std::vector<BlockedSlot> out;
    out.reserve(indices.size());
    for (const auto& idx : indices)
      out.push_back({base_space(idx), spins[graph.positions.at(idx)]});
    return out;
  };
  const auto bra_s = make_slots(tensor.bra());
  const auto ket_s = make_slots(tensor.ket());
  const auto aux_s = make_slots(tensor.aux());
  const auto symm = tensor.symmetry();
  const bool reorder = symm == Symmetry::Antisymm || symm == Symmetry::Symm;
  const bool antisymm = symm == Symmetry::Antisymm;

  const auto build = [&](bool flip) {
    auto b = bra_s, k = ket_s, a = aux_s;
    if (flip) {
      for (auto& s : b) s.spin = 1 - s.spin;
      for (auto& s : k) s.spin = 1 - s.spin;
      for (auto& s : a) s.spin = 1 - s.spin;
    }
    std::vector<std::size_t> bp(b.size()), kp(k.size());
    int sign = 1;
    if (reorder) {
      int bs = 1, ks = 1;
      std::tie(bp, bs) = sort_slots(b, antisymm);
      std::tie(kp, ks) = sort_slots(k, antisymm);
      sign = bs * ks;
    } else {
      std::iota(bp.begin(), bp.end(), std::size_t{0});
      std::iota(kp.begin(), kp.end(), std::size_t{0});
    }
    std::vector<BlockedSlot> key;
    key.reserve(b.size() + k.size() + a.size());
    for (const auto p : bp) key.push_back(b[p]);
    for (const auto p : kp) key.push_back(k[p]);
    for (const auto& s : a) key.push_back(s);
    return std::tuple{std::move(bp), std::move(kp), sign, std::move(key)};
  };

  auto best = build(false);
  if (spin_free) {
    auto flipped = build(true);
    if (std::get<3>(flipped) < std::get<3>(best)) best = std::move(flipped);
  }
  return {std::move(std::get<0>(best)), std::move(std::get<1>(best)),
          std::get<2>(best)};
}

BlockedLeafKey blocked_leaf_key(const EvalExprBTAS& node,
                                const BlockedAssignment& assignment,
                                const IndexGraph& graph, bool spin_free) {
  const auto& tensor = node.expr()->as<Tensor>();
  BlockedLeafKey key{std::wstring(tensor.label()), {}};
  for (const auto& index : tensor.const_indices())
    key.slots.push_back(
        {base_space(index), assignment.spins[graph.positions.at(index)]});
  if (spin_free) {
    auto flipped = key.slots;
    for (auto& s : flipped) s.spin = 1 - s.spin;
    if (flipped < key.slots) key.slots = std::move(flipped);
  }
  return key;
}

// Returns the spin-flip multiplicity factor (0 = skip, 1 = self-conjugate or
// fixed free spin, 2 = represents both this orbit and its spin-flipped image).
int spin_free_factor(const IndexGraph& graph,
                     const container::svector<Index>& free,
                     const std::vector<int>& spins, bool spin_free) {
  if (!spin_free) return 1;
  if (free.empty()) {
    std::vector<int> flipped(spins.size());
    for (std::size_t i = 0; i < spins.size(); ++i) flipped[i] = 1 - spins[i];
    for (const auto& group : graph.equivalent) {
      std::size_t beta = 0;
      for (const auto i : group) beta += static_cast<std::size_t>(flipped[i]);
      const std::size_t alpha = group.size() - beta;
      for (std::size_t k = 0; k < group.size(); ++k)
        flipped[group[k]] = k < alpha ? 0 : 1;
    }
    return flipped < spins ? 0 : (flipped > spins ? 2 : 1);
  }
  if (free.size() == 2) return spins[graph.positions.at(free[0])] == 0 ? 1 : 0;
  return spins[graph.positions.at(free[0])] == 0 &&
                 spins[graph.positions.at(free[1])] == 1
             ? 1
             : 0;
}

PreparedBlockedTerm prepare_blocked(const ExprPtr& term,
                                    const SpaceExtents& extents,
                                    std::wstring_view target_space,
                                    bool spin_free) {
  PreparedBlockedTerm result;
  ExprPtr coefficient;
  std::tie(coefficient, result.free) = split_term(term);
  for (const auto& idx : result.free)
    if (base_space(idx) != target_space)
      throw std::invalid_argument(
          "Residual operator index does not belong to the target space.");
  result.graph = index_graph(coefficient, result.free);

  std::size_t tensor_count = 0;
  for (const auto& factor : coefficient.as<Product>().factors())
    if (factor.is<Tensor>()) ++tensor_count;

  using LeafOrders = std::vector<
      std::pair<std::vector<std::size_t>, std::vector<std::size_t>>>;
  struct ExtentGroup {
    ResultExpr optimized;
    std::vector<std::pair<LeafOrders, std::vector<BlockedAssignment>>> groups;
  };
  std::map<std::vector<std::size_t>, std::size_t> extent_to_group;
  std::vector<ExtentGroup> extent_groups;

  enumerate_spins(result.graph, [&](const std::vector<int>& spins) {
    const int factor =
        spin_free_factor(result.graph, result.free, spins, spin_free);
    if (factor == 0) return;
    std::vector<std::size_t> dims;
    dims.reserve(result.graph.indices.size());
    for (std::size_t i = 0; i < result.graph.indices.size(); ++i) {
      const auto ext =
          space_extent(extents, base_space(result.graph.indices[i]), spins[i]);
      if (ext == 0) return;
      dims.push_back(ext);
    }
    auto found = extent_to_group.find(dims);
    if (found == extent_to_group.end()) {
      found = extent_to_group.emplace(dims, extent_groups.size()).first;
      auto rhs =
          tensor_count == 0 ? simplify(coefficient->clone()) : coefficient;
      ResultExpr base =
          result.free.empty()
              ? ResultExpr(Variable(L"E"), rhs->clone())
              : ResultExpr(
                    Tensor(L"R",
                           bra(container::svector<Index>(
                               result.free.begin(),
                               result.free.begin() + result.free.size() / 2)),
                           ket(container::svector<Index>(
                               result.free.begin() + result.free.size() / 2,
                               result.free.end())),
                           TensorSymmetries{
                               .perm = Symmetry::Nonsymm,
                               .hermiticity = Hermiticity::NonHermitian,
                               .column = ColumnSymmetry::Nonsymm}),
                    rhs->clone());
      if (tensor_count > 2) {
        OptimizeOptions options;
        options.objective_function = ObjectiveFunction::DenseTimeSpace;
        options.idx_to_extent = [&](const Index& index) {
          return dims[result.graph.positions.at(index)];
        };
        sequant::optimize(base, options);
      }
      extent_groups.push_back({std::move(base), {}});
    }
    auto& eg = extent_groups[found->second];
    LeafOrders orders;
    int sign = 1;
    eg.optimized.expression()->visit(
        [&](const ExprPtr& node) {
          if (!node->is<Tensor>()) return;
          auto [bp, kp, phase] = canonicalize_leaf(node->as<Tensor>(), spins,
                                                   result.graph, spin_free);
          sign *= phase;
          orders.emplace_back(std::move(bp), std::move(kp));
        },
        true);
    const double weight =
        static_cast<double>(factor * sign) *
        static_cast<double>(multiplicity(result.graph, spins));
    auto lg =
        std::find_if(eg.groups.begin(), eg.groups.end(),
                     [&](const auto& entry) { return entry.first == orders; });
    if (lg == eg.groups.end())
      eg.groups.push_back({std::move(orders), {{0, weight, spins}}});
    else
      lg->second.push_back({0, weight, spins});
  });

  for (auto& eg : extent_groups) {
    for (std::size_t g = 0; g < eg.groups.size(); ++g) {
      auto& [orders, assignments] = eg.groups[g];
      auto expr = g + 1 == eg.groups.size() ? std::move(eg.optimized)
                                            : eg.optimized.clone();
      std::size_t leaf_idx = 0;
      expr.expression()->visit(
          [&](ExprPtr& node) {
            if (!node->is<Tensor>()) return;
            const auto& leaf = node->as<Tensor>();
            const auto& [bp, kp] = orders[leaf_idx++];
            container::svector<Index> new_bra, new_ket, new_aux;
            for (const auto p : bp) new_bra.push_back(leaf.bra()[p]);
            for (const auto p : kp) new_ket.push_back(leaf.ket()[p]);
            new_aux.assign(leaf.aux().begin(), leaf.aux().end());
            node = ex<Tensor>(
                leaf.label(), bra(new_bra), ket(new_ket), aux(new_aux),
                TensorSymmetries{.perm = Symmetry::Nonsymm,
                                 .hermiticity = Hermiticity::NonHermitian,
                                 .column = ColumnSymmetry::Nonsymm});
          },
          true);
      auto tree = binarize<EvalExprBTAS>(expr);
      std::vector<std::size_t> free_of_canon;
      if (!result.free.empty()) {
        for (const auto& idx : tree->canon_indices())
          free_of_canon.push_back(static_cast<std::size_t>(
              std::find(result.free.begin(), result.free.end(), idx) -
              result.free.begin()));
      }
      const auto plan_index = result.plans.size();
      result.plans.push_back({std::move(tree), std::move(free_of_canon)});
      for (auto& assignment : assignments) {
        assignment.plan_index = plan_index;
        result.assignments.push_back(std::move(assignment));
      }
    }
  }
  return result;
}

std::map<BlockedLeafKey, ResultPtr> materialize_leaves(
    const std::vector<PreparedBlockedTerm>& prepared,
    const SpaceExtents& extents, bool spin_free,
    const LeafBlockProvider& provide_leaves) {
  std::map<BlockedLeafKey, std::size_t> key_to_index;
  std::vector<BlockedLeafKey> keys;
  for (const auto& term : prepared)
    for (const auto& assignment : term.assignments)
      term.plans[assignment.plan_index].tree.visit_leaf(
          [&](const EvalNodeBTAS& node) {
            if (node->result_type() != ResultType::Tensor) return;
            auto key =
                blocked_leaf_key(*node, assignment, term.graph, spin_free);
            if (key_to_index.emplace(key, keys.size()).second)
              keys.push_back(std::move(key));
          });
  if (keys.empty()) return {};

  std::vector<LeafBlock> blocks;
  blocks.reserve(keys.size());
  for (const auto& key : keys) {
    LeafBlock block{key.label, {}, {}, {}};
    for (const auto& s : key.slots) {
      block.spaces.push_back(s.space);
      block.spins.push_back(s.spin);
      block.extents.push_back(space_extent(extents, s.space, s.spin));
    }
    tensor_size(block.extents);
    blocks.push_back(std::move(block));
  }

  std::vector<BTensor> tensors(blocks.size());
  std::vector<bool> allocated(blocks.size(), false);
  const LeafAllocator allocate = [&](std::size_t index) -> std::span<double> {
    if (index >= blocks.size())
      throw std::out_of_range("Leaf block index out of range.");
    if (!allocated[index]) {
      tensors[index] = BTensor{btas::Range{blocks[index].extents}};
      allocated[index] = true;
    }
    return {tensors[index].data(), tensors[index].size()};
  };
  provide_leaves(blocks, allocate);

  std::map<BlockedLeafKey, ResultPtr> leaves;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    if (!allocated[i])
      throw std::invalid_argument(
          "LeafBlockProvider did not allocate every requested leaf block.");
    leaves.emplace(std::move(keys[i]), eval_result<ResultTensorBTAS<BTensor>>(
                                           std::move(tensors[i])));
  }
  return leaves;
}

void antisymmetrize_same_spin_in_place(Eigen::VectorXd& block, std::size_t m) {
  for (std::size_t p = 0; p < m; ++p)
    for (std::size_t q = 0; q < m; ++q) {
      if (p == q) {
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t s = 0; s < m; ++s)
            block[index4(p, q, r, s, m)] = 0.0;
        continue;
      }
      if (p > q) continue;
      for (std::size_t r = 0; r < m; ++r) {
        block[index4(p, q, r, r, m)] = 0.0;
        block[index4(q, p, r, r, m)] = 0.0;
        for (std::size_t s = r + 1; s < m; ++s) {
          const auto i0 = index4(p, q, r, s, m), i1 = index4(q, p, r, s, m),
                     i2 = index4(p, q, s, r, m), i3 = index4(q, p, s, r, m);
          const double v = block[i0] - block[i1] - block[i2] + block[i3];
          block[i0] = v;
          block[i1] = -v;
          block[i2] = -v;
          block[i3] = v;
        }
      }
    }
}

// Adds v(qpsr) to every element v(pqrs) of the spin-free alpha-beta block.
void complete_spin_free_ab_in_place(Eigen::VectorXd& block, std::size_t m) {
  const auto n = static_cast<Eigen::Index>(m);
  std::vector<Eigen::Index> swapped;
  for (Eigen::Index p = 0; p < n; ++p)
    for (Eigen::Index q = 0; q < n; ++q) swapped.push_back(q * n + p);
  Eigen::Map<RowMatrix> pairs(block.data(), n * n, n * n);
  pairs = (pairs + pairs(swapped, swapped)).eval();
}

// Adds one evaluated term and spin assignment to `total`.
void add_blocked_result(const BlockedItemResult& item,
                        const std::vector<PreparedBlockedTerm>& prepared,
                        std::size_t m, SpinBlockedOperator& total) {
  const auto& term = prepared[item.term_index];
  const auto& assignment = term.assignments[item.assignment_index];
  if (term.free.empty()) {
    total.scalar += item.scalar;
    return;
  }
  const auto spin = [&](std::size_t k) {
    return assignment.spins[term.graph.positions.at(term.free[k])];
  };
  // Strides of the residual creators then annihilators in the target block.
  std::vector<std::size_t> strides{1, m};
  double weight = assignment.weight;
  double* target = total.one_body[spin(0)].data();
  if (term.free.size() == 4) {
    strides = {m * m * m, m * m, m, 1};
    int channel = 2 * spin(0);
    if (spin(0) != spin(1)) {
      channel = 1;
      if (spin(0) == 1) {
        std::swap(strides[0], strides[1]);
        weight = -weight;
      }
      if (spin(2) == 1) {
        std::swap(strides[2], strides[3]);
        weight = -weight;
      }
    }
    target = total.two_body[channel].data();
  }
  const auto& plan = term.plans[assignment.plan_index];
  std::vector<std::vector<std::size_t>> offsets(strides.size());
  for (std::size_t axis = 0; axis < strides.size(); ++axis)
    for (std::size_t i = 0; i < m; ++i)
      offsets[axis].push_back(i * strides[plan.free_of_canon[axis]]);
  scatter_add(item.tensor->get<BTensor>().data(), target, weight, offsets);
}

}  // namespace

SpinBlockedOperator evaluate(const sequant::ExprPtr& expression,
                             const SpaceExtents& extents,
                             std::wstring_view target_space, bool spin_free,
                             const LeafBlockProvider& provide_leaves) {
  if (spin_free)
    for (const auto& [name, counts] : extents)
      if (counts[0] != counts[1])
        throw std::invalid_argument(
            "Spin-free evaluation requires equal alpha and beta extents.");
  std::size_t m = 0;
  if (!target_space.empty()) {
    const auto found = extents.find(std::wstring(target_space));
    if (found == extents.end())
      throw std::invalid_argument("Target space is missing from extents.");
    if (found->second[0] != found->second[1])
      throw std::invalid_argument(
          "Spin-blocked operator requires equal alpha and beta target "
          "extents.");
    m = found->second[0];
  }
  const auto m4 = tensor_size({m, m, m, m});
  const auto mi = static_cast<Eigen::Index>(m);
  SpinBlockedOperator total;
  for (auto& one_body : total.one_body)
    one_body = Eigen::MatrixXd::Zero(mi, mi);
  for (const int channel : {0, 1, 2})
    if (!spin_free || channel == 1)
      total.two_body[channel] =
          Eigen::VectorXd::Zero(static_cast<Eigen::Index>(m4));

  std::vector<ExprPtr> terms;
  if (expression.is<Sum>()) {
    for (const auto& term : expression.as<Sum>().summands())
      if (!term->is_zero()) terms.push_back(term);
  } else if (!expression->is_zero()) {
    terms.push_back(expression);
  }
  const auto ctx = get_default_context_snapshot();
  std::vector<PreparedBlockedTerm> prepared;
  prepared.reserve(terms.size());
  run_ordered<PreparedBlockedTerm>(
      terms.size(), std::numeric_limits<std::size_t>::max(), ctx,
      [&](std::size_t index) {
        return prepare_blocked(terms[index], extents, target_space, spin_free);
      },
      [&](PreparedBlockedTerm term) { prepared.push_back(std::move(term)); });

  std::vector<std::pair<std::size_t, std::size_t>> items;
  for (std::size_t t = 0; t < prepared.size(); ++t)
    for (std::size_t a = 0; a < prepared[t].assignments.size(); ++a)
      items.emplace_back(t, a);
  const auto leaves =
      materialize_leaves(prepared, extents, spin_free, provide_leaves);

  run_ordered<BlockedItemResult>(
      items.size(),
      std::max<std::size_t>(
          1, lookahead_element_budget / std::max<std::size_t>(1, m4)),
      ctx,
      [&](std::size_t index) {
        const auto [t, a] = items[index];
        const auto& term = prepared[t];
        const auto& assignment = term.assignments[a];
        const auto& plan = term.plans[assignment.plan_index];
        const auto leaf_fn = [&](const EvalNodeBTAS& node) -> ResultPtr {
          if (node->result_type() != ResultType::Tensor)
            return eval_result<ResultScalar<double>>(
                node->as_constant().value<double>());
          const auto& block = leaves.at(
              blocked_leaf_key(*node, assignment, term.graph, spin_free));
          return node->canon_phase() == -1 ? block->mult_by_phase(-1) : block;
        };
        BlockedItemResult result{t, a, 0.0, {}};
        if (term.free.empty())
          result.scalar = assignment.weight *
                          sequant::evaluate(plan.tree, leaf_fn)->get<double>();
        else
          result.tensor = sequant::evaluate(plan.tree, leaf_fn);
        return result;
      },
      [&](const BlockedItemResult& item) {
        add_blocked_result(item, prepared, m, total);
      });

  if (spin_free) {
    total.one_body[1] = total.one_body[0];
    complete_spin_free_ab_in_place(total.two_body[1], m);
  } else {
    antisymmetrize_same_spin_in_place(total.two_body[0], m);
    antisymmetrize_same_spin_in_place(total.two_body[2], m);
  }
  return total;
}

}  // namespace qdk::chemistry::algorithms::microsoft::sequant_evaluation
