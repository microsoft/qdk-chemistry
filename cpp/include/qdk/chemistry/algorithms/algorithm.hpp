// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "qdk/chemistry/data/settings.hpp"
#include "qdk/chemistry/exceptions.hpp"
#include "qdk/chemistry/utils/hash_context.hpp"
#include "qdk/chemistry/utils/logger.hpp"

namespace qdk::chemistry::algorithms {

namespace detail {
struct DeprecationAccess;
}  // namespace detail

/**
 * @brief Base class for algorithms
 *
 * This class automatically generates a run() method that locks settings
 * and delegates to _run_impl().
 *
 * @tparam Derived The derived algorithm class such as ScfSolver
 * @tparam ReturnType The return type of the algorithm's run() and _run_impl()
 *         methods
 * @tparam Args Parameter pack containing the types of input arguments required
 *         by the algorithm
 *
 * Usage:
 * @code
 * class ScfSolver : public Algorithm<ScfSolver,
 *                   std::pair<double, std::shared_ptr<Wavefunction>>,
 *                   std::shared_ptr<Structure>, int, int> {
 *  protected:
 *   std::pair<double, std::shared_ptr<Wavefunction>> _run_impl(
 *     std::shared_ptr<Structure> structure, int charge, int spin) const
 * override;
 * };
 * @endcode
 */
template <typename Derived, typename ReturnType, typename... Args>
class Algorithm {
 public:
  Algorithm() = default;
  Algorithm(const Algorithm&) = delete;
  Algorithm& operator=(const Algorithm&) = delete;
  virtual ~Algorithm() = default;

  /**
   * @brief Auto-generated run() method
   *
   * Automatically locks settings and delegates to _run_impl()
   *
   * @param args Arguments forwarded to _run_impl() - types specified by the
   * Args parameter pack
   * @return ReturnType The result from executing _run_impl()
   */
  virtual ReturnType run(Args... args) const {
    this->lock_settings();
    return this->_run_impl(std::forward<Args>(args)...);
  }

  /**
   * @brief Compute a deterministic content hash for a run with these inputs.
   *
   * Hashes the algorithm type, algorithm name, current settings, and arguments
   * that would be passed to run(). The result identifies a run for cache and
   * checkpoint/restart workflows among compatible builds.
   *
   * @param args Arguments that would be forwarded to run()
   * @return 16-character hex content hash
   */
  virtual std::string hash(Args... args) const {
    qdk::chemistry::utils::HashContext ctx;
    using qdk::chemistry::utils::hash_value;
    hash_value(ctx, this->type_name());
    hash_value(ctx, this->name());
    hash_value(ctx, this->_settings->content_hash());
    hash_value(ctx, static_cast<uint64_t>(sizeof...(Args)));
    (hash_value(ctx, args), ...);
    return ctx.hexdigest();
  }

  /**
   * @brief Access the algorithm's settings
   *
   * @return Reference to the algorithm's Settings object
   */
  data::Settings& settings() { return *_settings; }

  /**
   * @brief Access the algorithm's name
   *
   * @return The algorithm's name
   */
  virtual std::string name() const = 0;

  /**
   * @brief Access the algorithm's aliases
   *
   * The name aliases for this algorithm, including the primary name.
   * By default, returns a vector containing only the primary name.
   *
   * @return A vector of name aliases
   */
  virtual std::vector<std::string> aliases() const { return {this->name()}; }

  /**
   * @brief Access the algorithm's type name
   *
   * @return The algorithm's type name
   */
  virtual std::string type_name() const = 0;

 protected:
  /**
   * @brief Lock settings before execution
   */
  void lock_settings() const { this->_settings->lock(); }

  /**
   * @brief Internal hook for construction-time deprecation warnings.
   *
   * Deprecated implementations may override this to provide replacement
   * guidance that factories and language bindings emit when they construct the
   * implementation. The default returns std::nullopt so ordinary algorithms do
   * not participate in deprecation-warning plumbing.
   *
   * @return Warning text to emit at construction time, or std::nullopt when the
   *         implementation is not deprecated.
   */
  virtual std::optional<std::string> _deprecation_message() const {
    return std::nullopt;
  }

  friend struct detail::DeprecationAccess;

  /**
   * @brief Create a nested algorithm from an AlgorithmRef stored in settings.
   *
   * Reads the AlgorithmRef at the given settings key, uses the specified
   * factory to create the algorithm, and applies any nested settings
   * overrides.
   *
   * @tparam FactoryType The AlgorithmFactory subclass (e.g.
   *         HamiltonianConstructorFactory)
   * @param key The settings key holding the AlgorithmRef
   * @return A shared pointer to the created nested algorithm
   * @throws SettingNotFound if key doesn't exist
   * @throws SettingTypeMismatch if the value is not an AlgorithmRef
   * @throws std::runtime_error if the factory cannot create the algorithm
   */
  template <typename FactoryType>
  typename FactoryType::return_type _create_nested(
      const std::string& key) const {
    auto ref = this->_settings->template get<data::AlgorithmRef>(key);
    if (ref.get_algorithm_type() != FactoryType::algorithm_type_name()) {
      throw std::runtime_error("AlgorithmRef type mismatch for settings key '" +
                               key + "': expected '" +
                               FactoryType::algorithm_type_name() +
                               "' but got '" + ref.get_algorithm_type() + "'");
    }
    auto instance = FactoryType::create(ref.get_algorithm_name());
    if (ref.get_settings()) {
      instance->settings().update(*ref.get_settings());
    }
    return instance;
  }

  /**
   * @brief Implementation method that derived classes must override
   *
   * @param args Input arguments - types specified by the Args parameter pack
   * @return ReturnType The computed result of the algorithm
   */
  virtual ReturnType _run_impl(Args... args) const = 0;

  /**
   * @brief The algorithm's settings, to be replaced by derived classes
   */
  std::shared_ptr<data::Settings> _settings =
      std::make_shared<data::Settings>();
};

namespace detail {
/**
 * @brief Internal reader for protected deprecation-warning hooks.
 *
 * This is intentionally the only non-derived access path to
 * Algorithm::_deprecation_message(). It lets factories and language bindings
 * emit the same construction-time warnings without exposing deprecation
 * metadata as part of the public Algorithm API.
 */
struct DeprecationAccess {
  template <typename Derived, typename ReturnType, typename... Args>
  static std::optional<std::string> message(
      const Algorithm<Derived, ReturnType, Args...>& algorithm) {
    return algorithm._deprecation_message();
  }
};

/// Serializes access to the registries of the algorithm factories
inline std::recursive_mutex registry_mutex;

/// Depth of nested first uses of the registries
inline int registry_depth = 0;

/**
 * @brief Run plugins in order, reporting a plugin that throws as a warning.
 *
 * @param plugins Names and functions of the plugins
 */
void run_plugins(
    std::initializer_list<std::pair<const char*, void (*)()>> plugins);

/**
 * @brief Run the plugins of the add-ons built into the library, once.
 *
 * Called with registry_mutex held.
 */
void load_plugins();
}  // namespace detail

/**
 * @brief Base class template for algorithm factories
 *
 * This class provides a generic factory pattern for creating algorithm
 * instances based on string keys. It allows for easy extension and registration
 * of different algorithm implementations.
 *
 * Template parameters:
 * @tparam BaseAlgorithmType The base algorithm type that every registered
 *         implementation inherits from and whose run() signature is enforced.
 * @tparam Derived The factory type that implements algorithm-specific
 *         registration helpers (default names, etc.).
 *
 * Usage:
 * @code
 * // Define a concrete factory for ScfSolver
 * struct ScfSolverFactory : public AlgorithmFactory<ScfSolver> {
 *   // Optional: override default_key() for custom default behavior
 * };
 *
 * // Register implementations
 * ScfSolverFactory::register_instance("hf", []() {
 *   return std::make_unique<HartreeFockSolver>();
 * });
 *
 * // Create instances
 * auto solver = ScfSolverFactory::create("hf");
 * @endcode
 */
template <typename BaseAlgorithmType, typename Derived>
class AlgorithmFactory {
 public:
  using return_type = std::shared_ptr<BaseAlgorithmType>;
  using functor_type = std::function<return_type(void)>;

  /**
   * @brief Create an algorithm instance.
   *
   * This method creates an algorithm based on the provided key.
   * If no key is provided or the key is empty, it defaults to the first
   * registered implementation.
   * To check any returned implementations, for its name use the name() method
   * of the created instance.
   * To list all available implementations, use the available() method of the
   * factory.
   *
   * @param name The name to identify the desired algorithm implementation.
   * @param suppress_warnings Whether to suppress creation-time warnings.
   * @return A shared pointer to the created algorithm instance.
   * @throws std::runtime_error if the name is not found in the registry.
   */
  static return_type create(const std::string& name = "",
                            bool suppress_warnings = false) {
    auto instance = create_impl(name);
    if (!suppress_warnings) {
      if (const auto message = detail::DeprecationAccess::message(*instance)) {
        QDK_LOGGER().warn(*message);
      }
    }
    return instance;
  }

 private:
  static return_type create_impl(const std::string& name) {
    std::string key = name;
    if (key.empty()) {
      key = Derived::default_algorithm_name();
    }

    auto& reg = registry();
    const auto alias_it = alias_registry().find(key);
    if (alias_it != alias_registry().end()) {
      key = alias_it->second;
    }
    auto it = reg.find(key);
    if (it == reg.end()) {
      throw std::runtime_error(
          "Algorithm factory for " + Derived::algorithm_type_name() +
          ": Algorithm with name '" + key +
          "' not found in registry, available options are: " + ([]() {
            std::string available_keys;
            const auto& reg = registry();
            for (const auto& [k, _] : reg) {
              if (!available_keys.empty()) {
                available_keys += ", ";
              }
              available_keys += k;
            }
            return available_keys;
          })());
    }

    auto instance = it->second();
    if (!instance) {
      throw std::runtime_error(
          "Algorithm factory for " + Derived::algorithm_type_name() +
          ": Algorithm with name '" + key + "' returned nullptr");
    }
    return instance;
  }

 public:
  /**
   * @brief Register a new algorithm implementation.
   *
   * This method allows the registration of a new algorithm implementation
   * with a unique key. If the key already exists, an exception is thrown.
   * The algorithm is registered under its primary name and all its aliases.
   *
   * @param func The function that creates the algorithm instance.
   * @throws DuplicateRegistrationError if a name or alias already exists.
   * @throws std::runtime_error if the algorithm type does not match the
   * factory.
   */
  static void register_instance(functor_type func) {
    auto& reg = registry();
    auto tmp = func();

    // Verify type name matches
    if (tmp->type_name() != Derived::algorithm_type_name()) {
      throw std::runtime_error(
          "Algorithm factory for " + Derived::algorithm_type_name() +
          ": algorithm with name '" + tmp->name() +
          "' has incorrect algorithm type: " + tmp->type_name() +
          " expected is: " + Derived::algorithm_type_name());
    }

    const auto name = tmp->name();
    const auto aliases = tmp->aliases();
    auto& alias_reg = alias_registry();

    if (name.empty()) {
      throw std::invalid_argument("Algorithm factory for " +
                                  Derived::algorithm_type_name() +
                                  ": algorithm name must not be empty");
    }
    if (reg.find(name) != reg.end() ||
        alias_reg.find(name) != alias_reg.end()) {
      throw DuplicateRegistrationError("Algorithm factory for " +
                                       Derived::algorithm_type_name() +
                                       ": algorithm with name/alias '" + name +
                                       "' already exists in registry");
    }

    // Check the alias contract and all lookup-key clashes first.
    std::unordered_set<std::string> unique_aliases;
    bool contains_name = false;
    for (const auto& alias : aliases) {
      if (alias.empty()) {
        throw std::invalid_argument("Algorithm factory for " +
                                    Derived::algorithm_type_name() +
                                    ": aliases must not contain an empty name");
      }
      if (!unique_aliases.emplace(alias).second) {
        throw DuplicateRegistrationError(
            "Algorithm factory for " + Derived::algorithm_type_name() +
            ": algorithm with name/alias '" + alias +
            "' already exists in registry");
      }
      if (alias == name) {
        contains_name = true;
        continue;
      }
      if (reg.find(alias) != reg.end() ||
          alias_reg.find(alias) != alias_reg.end()) {
        throw DuplicateRegistrationError(
            "Algorithm factory for " + Derived::algorithm_type_name() +
            ": algorithm with name/alias '" + alias +
            "' already exists in registry");
      }
    }
    if (!contains_name) {
      throw std::invalid_argument(
          "Algorithm factory for " + Derived::algorithm_type_name() +
          ": algorithm '" + name +
          "' must include its canonical name in aliases");
    }

    reg.emplace(name, std::move(func));
    for (const auto& alias : aliases) {
      if (alias != name) {
        alias_reg.emplace(alias, name);
      }
    }
  }

  /**
   * @brief Unregister an algorithm implementation.
   *
   * This method removes a previously registered algorithm implementation
   * from the registry.
   *
   * @param key The key identifying the algorithm implementation to remove.
   * @return true if the key was found and removed, false otherwise.
   */
  static bool unregister_instance(const std::string& key) {
    auto& reg = registry();
    auto it = reg.find(key);
    if (it != reg.end()) {
      reg.erase(it);
      auto& aliases = alias_registry();
      for (auto alias_it = aliases.begin(); alias_it != aliases.end();) {
        if (alias_it->second == key) {
          alias_it = aliases.erase(alias_it);
        } else {
          ++alias_it;
        }
      }
      return true;
    }
    return false;
  }

  /**
   * @brief Get a list of all available algorithm keys.
   *
   * This method returns a vector containing all registered keys for algorithm
   * implementations.
   *
   * @return A vector of strings representing the available algorithm keys.
   */
  static std::vector<std::string> available() {
    std::vector<std::string> keys;
    const auto& reg = registry();
    keys.reserve(reg.size());
    for (const auto& [key, _] : reg) {
      keys.push_back(key);
    }
    return keys;
  }

  /**
   * @brief Check if a key exists in the registry.
   *
   * @param key The key to check.
   * @return true if the key exists, false otherwise.
   */
  static bool has(const std::string& key) {
    return registry().find(key) != registry().end() ||
           alias_registry().find(key) != alias_registry().end();
  }

  /**
   * @brief Clear all registered implementations.
   *
   * This method removes all entries from the registry. Use with caution.
   */
  static void clear() {
    registry().clear();
    alias_registry().clear();
  }

 protected:
  /**
   * @brief Get the factory registry.
   *
   * This method returns a reference to the static registry that stores
   * the mapping between keys and factory functions. Each instantiation
   * of the template has its own registry.
   *
   * @return Reference to the registry map.
   */
  static std::unordered_map<std::string, functor_type>& registry() {
    static std::unordered_map<std::string, functor_type> instance;
    // The first use registers the built-in implementations and, at the end of
    // the outermost first use, the plugins; other threads wait for both.
    std::lock_guard<std::recursive_mutex> lock(detail::registry_mutex);
    static bool initialized = false;
    if (!initialized) {
      initialized = true;
      ++detail::registry_depth;
      Derived::register_default_instances();
      if (detail::registry_depth == 1) detail::load_plugins();
      --detail::registry_depth;
    }
    return instance;
  }

  /**
   * @brief Get the lookup-only alias-to-canonical-name mapping.
   *
   * @return Reference to the alias registry.
   */
  static std::unordered_map<std::string, std::string>& alias_registry() {
    static std::unordered_map<std::string, std::string> instance;
    return instance;
  }
};

}  // namespace qdk::chemistry::algorithms
