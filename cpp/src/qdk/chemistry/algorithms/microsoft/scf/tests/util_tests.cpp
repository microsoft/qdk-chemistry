// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>
#include <qdk/chemistry/scf/config.h>
#include <qdk/chemistry/scf/core/basis_set.h>
#include <qdk/chemistry/scf/core/molecule.h>
#include <qdk/chemistry/scf/util/blas_threads.h>
#include <qdk/chemistry/scf/util/cache.h>
#include <qdk/chemistry/scf/util/class_registry.h>
#include <qdk/chemistry/scf/util/gauxc_util.h>
#include <qdk/chemistry/scf/util/int1e.h>
#include <qdk/chemistry/scf/util/singleton.h>

#include <Eigen/Dense>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <qdk/chemistry/utils/basis_archive.hpp>
#include <string>
#include <thread>
#include <vector>

#include "scf/guess.h"
#include "scf_algorithm/asahf.h"
#include "test_common.h"

//==============================================================================
// Cache Tests
//==============================================================================

using namespace qdk::chemistry::scf;
struct Dummy {
  int x;
  std::string y;
  Dummy(int x_, std::string y_) : x(x_), y(std::move(y_)) {}
};

TEST(CacheTest, InsertAndRetrieve) {
  util::Cache<Dummy> cache;
  Dummy* obj = cache.emplace(1, 42, "bar");
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(obj->x, 42);
  EXPECT_EQ(obj->y, "bar");
  // Retrieval should return the same pointer
  Dummy* obj2 = cache.get(1);
  EXPECT_EQ(obj, obj2);
}

TEST(CacheTest, NotFound) {
  util::Cache<Dummy> cache;
  EXPECT_EQ(cache.get(999), nullptr);
}

TEST(CacheTest, EraseAndClear) {
  util::Cache<Dummy> cache;
  cache.emplace(1, 1, "one");
  cache.emplace(2, 2, "two");
  cache.erase(1);
  EXPECT_EQ(cache.get(1), nullptr);
  EXPECT_NE(cache.get(2), nullptr);
  cache.clear();
  EXPECT_EQ(cache.get(2), nullptr);
}

TEST(CacheTest, FindByIdentifierAndOperator) {
  util::Cache<Dummy> cache;
  std::string key = "hello";
  auto idx = std::hash<std::string>{}(key);
  cache.emplace(idx, 123, "world");
  // Test find_by_identifier
  Dummy* found = cache.find_by_identifier(key);
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->x, 123);
  EXPECT_EQ(found->y, "world");
  // Test operator[]
  Dummy* found2 = cache[key];
  EXPECT_EQ(found2, found);
  // Test const version
  const util::Cache<Dummy>& ccache = cache;
  const Dummy* cfound = ccache.find_by_identifier(key);
  EXPECT_EQ(cfound, found);
  const Dummy* cfound2 = ccache[key];
  EXPECT_EQ(cfound2, found);
}

//==============================================================================
// Singleton Tests
//==============================================================================

// A simple class for testing the Singleton utility
class TestSingleton {
 public:
  TestSingleton() : value_(0) {}

  explicit TestSingleton(int value) : value_(value) {}

  void setValue(int value) { value_ = value; }

  int getValue() const { return value_; }

  void increment() { ++value_; }

 private:
  int value_;
};

TEST(SingletonTest, BasicFunctionality) {
  using singleton_type = util::Singleton<TestSingleton>;
  // Reset any existing instance
  singleton_type::reset();

  // Get the singleton instance
  TestSingleton& instance1 = singleton_type::instance();

  // Set a value
  instance1.setValue(42);

  // Get another reference to the singleton instance
  TestSingleton& instance2 = singleton_type::instance();

  // Verify it's the same instance
  EXPECT_EQ(&instance1, &instance2);
  EXPECT_EQ(instance1.getValue(), 42);
  EXPECT_EQ(instance2.getValue(), 42);

  // Modify through the second reference
  instance2.setValue(100);

  // Verify the change is visible through the first reference
  EXPECT_EQ(instance1.getValue(), 100);
}

TEST(SingletonTest, ConstructorArgs) {
  using singleton_type = util::Singleton<TestSingleton>;
  // Reset any existing instance
  singleton_type::reset();

  // Get the singleton instance with constructor arguments
  TestSingleton& instance = singleton_type::instance(999);

  // Verify the constructor argument was used
  EXPECT_EQ(instance.getValue(), 999);
}

TEST(SingletonTest, MultipleTypes) {
  // Define a second test class
  class AnotherTestSingleton {
   public:
    AnotherTestSingleton() : value_("default") {}
    explicit AnotherTestSingleton(std::string value)
        : value_(std::move(value)) {}

    const std::string& getValue() const { return value_; }
    void setValue(const std::string& value) { value_ = value; }

   private:
    std::string value_;
  };

  using singleton_type = util::Singleton<TestSingleton>;
  using another_singleton_type = util::Singleton<AnotherTestSingleton>;

  // Reset any existing instances
  singleton_type::reset();
  another_singleton_type::reset();

  // Get instance of the first singleton type
  TestSingleton& instance1 = singleton_type::instance();
  instance1.setValue(42);

  // Get instance of the second singleton type
  AnotherTestSingleton& instance2 = another_singleton_type::instance();
  instance2.setValue("test-value");

  // Verify both singletons maintain their separate states
  EXPECT_EQ(instance1.getValue(), 42);
  EXPECT_EQ(instance2.getValue(), "test-value");
}

TEST(SingletonTest, ThreadSafety) {
  constexpr int NUM_THREADS = 10;

  // Use atomic variables and a mutex for thread synchronization in C++17
  std::atomic<int> ready_count(0);
  std::atomic<bool> start_flag(false);
  std::mutex mutex;
  std::condition_variable cv;

  // Use a unique class for this test to ensure we start with a fresh singleton
  class ThreadTestSingleton {
   public:
    ThreadTestSingleton() : counter_(0) {}
    void increment() { ++counter_; }
    int getCounter() const { return counter_; }

   private:
    std::atomic<int> counter_;
  };

  // Reset singleton at the start of the test
  util::Singleton<ThreadTestSingleton>::reset();

  auto thread_func = [&]() {
    // Signal that this thread is ready
    ready_count++;

    // Wait for all threads to be ready
    {
      std::unique_lock<std::mutex> lock(mutex);
      cv.wait(lock, [&]() { return start_flag.load(); });
    }

    // Get the singleton instance and increment the counter
    auto& singleton = util::Singleton<ThreadTestSingleton>::instance();
    for (int i = 0; i < 1000; ++i) {
      singleton.increment();
    }
  };

  // Launch threads
  std::vector<std::thread> threads;
  for (int i = 0; i < NUM_THREADS; ++i) {
    threads.emplace_back(thread_func);
  }

  // Wait for all threads to be ready
  while (ready_count.load() < NUM_THREADS) {
    std::this_thread::yield();
  }

  // Signal all threads to start
  {
    std::lock_guard<std::mutex> lock(mutex);
    start_flag = true;
  }
  cv.notify_all();

  // Wait for all threads to complete
  for (auto& t : threads) {
    if (t.joinable()) {
      t.join();
    }
  }

  // Verify the counter value
  auto& singleton = util::Singleton<ThreadTestSingleton>::instance();
  EXPECT_EQ(singleton.getCounter(), NUM_THREADS * 1000);
}

//==============================================================================
// ClassRegistry Tests
//==============================================================================

// A simple class for testing the ClassRegistry
class TestObject {
 public:
  TestObject() : value_(0) {}
  explicit TestObject(int value) : value_(value) {}

  void setValue(int value) { value_ = value; }

  int getValue() const { return value_; }

 private:
  int value_;
};

// Test identifier class with custom hash implementation
class TestIdentifier {
 public:
  explicit TestIdentifier(int id) : id_(id) {}

  int getId() const { return id_; }

  bool operator==(const TestIdentifier& other) const {
    return id_ == other.id_;
  }

 private:
  int id_;
};

// Hash specialization for TestIdentifier
namespace std {
template <>
struct hash<TestIdentifier> {
  size_t operator()(const TestIdentifier& id) const {
    return std::hash<int>{}(id.getId());
  }
};
}  // namespace std

// Specialized ClassRegistry for TestObject
using TestRegistry = util::ClassRegistry<TestObject, TestIdentifier>;

TEST(ClassRegistryTest, BasicFunctionality) {
  // Clear any existing entries in case other tests populated the registry
  TestRegistry::clear();

  // Create an identifier
  TestIdentifier id1(1);

  // Initially, the registry should not contain the object
  EXPECT_EQ(TestRegistry::find(id1), nullptr);

  // Create and store an object
  TestObject* obj1 = TestRegistry::get_or_create(id1, 42);
  EXPECT_NE(obj1, nullptr);
  EXPECT_EQ(obj1->getValue(), 42);

  // Verify the object can be retrieved from the registry
  TestObject* found1 = TestRegistry::find(id1);
  EXPECT_EQ(found1, obj1);
  EXPECT_EQ(found1->getValue(), 42);

  // Modify the object
  obj1->setValue(100);

  // Verify the change is visible through the registry
  TestObject* found2 = TestRegistry::find(id1);
  EXPECT_EQ(found2, obj1);
  EXPECT_EQ(found2->getValue(), 100);

  // Remove the object from the registry
  TestRegistry::remove(id1);

  // Verify the object is no longer in the registry
  EXPECT_EQ(TestRegistry::find(id1), nullptr);
}

TEST(ClassRegistryTest, MultipleObjects) {
  // Clear any existing entries
  TestRegistry::clear();

  // Create multiple identifiers
  TestIdentifier id1(1);
  TestIdentifier id2(2);
  TestIdentifier id3(3);

  // Create and store multiple objects
  TestObject* obj1 = TestRegistry::get_or_create(id1, 10);
  TestObject* obj2 = TestRegistry::get_or_create(id2, 20);
  TestObject* obj3 = TestRegistry::get_or_create(id3, 30);

  // Verify all objects were created with correct values
  EXPECT_EQ(obj1->getValue(), 10);
  EXPECT_EQ(obj2->getValue(), 20);
  EXPECT_EQ(obj3->getValue(), 30);

  // Verify objects can be retrieved independently
  EXPECT_EQ(TestRegistry::find(id1), obj1);
  EXPECT_EQ(TestRegistry::find(id2), obj2);
  EXPECT_EQ(TestRegistry::find(id3), obj3);

  // Remove one object
  TestRegistry::remove(id2);

  // Verify only that object is removed
  EXPECT_NE(TestRegistry::find(id1), nullptr);
  EXPECT_EQ(TestRegistry::find(id2), nullptr);
  EXPECT_NE(TestRegistry::find(id3), nullptr);

  // Clear all objects
  TestRegistry::clear();

  // Verify all objects are removed
  EXPECT_EQ(TestRegistry::find(id1), nullptr);
  EXPECT_EQ(TestRegistry::find(id2), nullptr);
  EXPECT_EQ(TestRegistry::find(id3), nullptr);
}

TEST(ClassRegistryTest, GetOrCreateReuse) {
  // Clear any existing entries
  TestRegistry::clear();

  // Create an identifier
  TestIdentifier id(1);

  // Create an object
  TestObject* obj1 = TestRegistry::get_or_create(id, 42);

  // Modify the object
  obj1->setValue(100);

  // Attempt to create an object with the same id but different constructor
  // value
  TestObject* obj2 = TestRegistry::get_or_create(id, 200);

  // Verify the existing object was returned (not a new one)
  EXPECT_EQ(obj1, obj2);
  EXPECT_EQ(obj2->getValue(),
            100);  // Should still have the modified value, not 200
}

TEST(ClassRegistryTest, MultipleRegistries) {
  // Define a second test class
  class AnotherTestObject {
   public:
    AnotherTestObject() : name_("default") {}
    explicit AnotherTestObject(std::string name) : name_(std::move(name)) {}

    const std::string& getName() const { return name_; }
    void setName(const std::string& name) { name_ = name; }

   private:
    std::string name_;
  };

  // Create another registry type
  using AnotherRegistry =
      util::ClassRegistry<AnotherTestObject, TestIdentifier>;

  // Clear both registries
  TestRegistry::clear();
  AnotherRegistry::clear();

  // Create an identifier
  TestIdentifier id(1);

  // Create objects in both registries
  TestObject* obj1 = TestRegistry::get_or_create(id, 42);
  AnotherTestObject* obj2 = AnotherRegistry::get_or_create(id, "test-name");

  // Verify both objects were created
  EXPECT_NE(obj1, nullptr);
  EXPECT_NE(obj2, nullptr);

  // Verify both objects have their own values
  EXPECT_EQ(obj1->getValue(), 42);
  EXPECT_EQ(obj2->getName(), "test-name");

  // Modify the objects
  obj1->setValue(100);
  obj2->setName("updated-name");

  // Verify the changes are visible through the registries
  TestObject* found1 = TestRegistry::find(id);
  AnotherTestObject* found2 = AnotherRegistry::find(id);

  EXPECT_EQ(found1->getValue(), 100);
  EXPECT_EQ(found2->getName(), "updated-name");
}

// Test with primitive type as key
TEST(ClassRegistryTest, PrimitiveKey) {
  // Create a registry with int as the key type
  using IntKeyRegistry = util::ClassRegistry<TestObject, int>;

  // Clear the registry
  IntKeyRegistry::clear();

  // Create and store objects with int keys
  TestObject* obj1 = IntKeyRegistry::get_or_create(42, 100);
  TestObject* obj2 = IntKeyRegistry::get_or_create(99, 200);

  // Verify objects were created with correct values
  EXPECT_EQ(obj1->getValue(), 100);
  EXPECT_EQ(obj2->getValue(), 200);

  // Verify objects can be retrieved by integer keys
  EXPECT_EQ(IntKeyRegistry::find(42), obj1);
  EXPECT_EQ(IntKeyRegistry::find(99), obj2);
  EXPECT_EQ(IntKeyRegistry::find(100), nullptr);  // Non-existent key
}

//==============================================================================
// GAUXCInput Hash Tests
//==============================================================================

// Regression guard: the GAUXC registry is keyed on GAUXCInput, so the
// functional name and spin treatment must contribute to the hash. Otherwise
// two calculations that share grid settings but differ only in functional (or
// spin) alias to the same cached GAUXC instance, silently reusing the wrong
// functional.
TEST(GauxcInputHashTest, FunctionalAndSpinArePartOfKey) {
  std::hash<GAUXCInput> hasher;

  GAUXCInput base;
  base.xc_name = "pbe";
  base.unrestricted = true;

  GAUXCInput different_functional = base;
  different_functional.xc_name = "m06-2x";
  EXPECT_NE(hasher(base), hasher(different_functional));

  GAUXCInput different_spin = base;
  different_spin.unrestricted = false;
  EXPECT_NE(hasher(base), hasher(different_spin));

  GAUXCInput identical = base;
  EXPECT_EQ(hasher(base), hasher(identical));
}

//==============================================================================
// Atom Guess Tests
//==============================================================================

TEST(AtomGuessTest, BasisSetMap) {
  // Test that the map correctly identifies equivalent basis sets
  auto mol = std::make_shared<Molecule>();
  mol->atomic_nums = {3};
  mol->n_atoms = 1;
  mol->atomic_charges = {3};
  mol->total_nuclear_charge = 3;
  mol->n_electrons = 3;
  mol->coords = {{0.0, 0.0, 0.0}};

  // Create two identical basis sets
  auto basis1 =
      BasisSet::from_database_json(mol, "sto-3g", BasisMode::PSI4, true, false);
  auto basis2 =
      BasisSet::from_database_json(mol, "sto-3g", BasisMode::PSI4, true, false);

  // Create same basis set with reversed shell order via JSON round-trip.
  // Lithium STO-3G has 3 shells, so reversing produces a different ordering
  // that the BasisEqChecker should reject.
  auto basis_json = basis1->to_json();
  std::reverse(basis_json["electron_shells"].begin(),
               basis_json["electron_shells"].end());
  auto basis3 = BasisSet::from_serialized_json(mol, basis_json);

  auto shell_only_basis = std::make_shared<BasisSet>(
      mol, basis1->shells, BasisMode::PSI4, true, false);
  auto shell_only_json = shell_only_basis->to_json();
  EXPECT_EQ(shell_only_json["atom_ecp_electrons"], std::vector<int>({0}));
  EXPECT_NO_THROW(BasisSet::from_serialized_json(mol, shell_only_json));

  auto invalid_ecp_json = shell_only_json;
  invalid_ecp_json["atom_ecp_electrons"] = std::vector<int>({-1});
  EXPECT_THROW(BasisSet::from_serialized_json(mol, invalid_ecp_json),
               std::runtime_error);
  invalid_ecp_json["atom_ecp_electrons"] = std::vector<int>({4});
  EXPECT_THROW(BasisSet::from_serialized_json(mol, invalid_ecp_json),
               std::runtime_error);

  // Create a different basis set (different basis name)
  auto basis4 =
      BasisSet::from_database_json(mol, "6-31g", BasisMode::PSI4, true, false);

  // Create different basis set (different atom)
  auto basis5 =
      BasisSet::from_database_json(mol, "sto-3g", BasisMode::PSI4, true, false);
  auto mol2 = std::make_shared<Molecule>();
  mol2->atomic_nums = {2};
  mol2->n_atoms = 1;
  mol2->atomic_charges = {2};
  mol2->total_nuclear_charge = 2;
  mol2->n_electrons = 2;
  mol2->coords = {{0.0, 0.0, 0.0}};
  // overwrite mol for basis5
  basis5->mol = mol2;

  // Create the map
  detail::BasisSetMap basis_map;
  // Insert basis1
  basis_map[*basis1] = RowMajorMatrix::Identity(basis1->num_atomic_orbitals,
                                                basis1->num_atomic_orbitals);
  // Retrieve using basis2 (should be the same)
  auto it2 = basis_map.find(*basis2);
  EXPECT_NE(it2, basis_map.end());
  EXPECT_TRUE(it2->second.isApprox(RowMajorMatrix::Identity(
      basis2->num_atomic_orbitals, basis2->num_atomic_orbitals)));
  // Retrieve using basis3 (should not be found — shells are reversed)
  auto it3 = basis_map.find(*basis3);
  EXPECT_EQ(it3, basis_map.end());
  // Retrieve using basis4 (should not be found)
  auto it4 = basis_map.find(*basis4);
  EXPECT_EQ(it4, basis_map.end());
  // Retrieve using basis5 (should not be found)
  auto it5 = basis_map.find(*basis5);
  EXPECT_EQ(it5, basis_map.end());
}

TEST(AtomGuessTest, InvalidEcpJsonDoesNotMutateMolecule) {
  auto mol = std::make_shared<Molecule>();
  mol->atomic_nums = {47, 1};
  mol->n_atoms = 2;
  mol->atomic_charges = {47, 1};
  mol->total_nuclear_charge = 48;
  mol->n_electrons = 48;
  mol->coords = {{{0.0, 0.0, 0.0}}, {{5.0, 0.0, 0.0}}};

  auto basis = BasisSet::from_database_json(mol, "def2-svp", BasisMode::RAW,
                                            true, false);
  auto basis_json = basis->to_json();

  mol->atomic_charges = {47, 1};
  mol->total_nuclear_charge = 48;
  mol->n_electrons = 48;
  basis_json["atom_ecp_electrons"] = std::vector<int>({28, 2});

  EXPECT_THROW(BasisSet::from_serialized_json(mol, basis_json),
               std::runtime_error);
  EXPECT_EQ(mol->atomic_charges, std::vector<uint64_t>({47, 1}));
  EXPECT_EQ(mol->total_nuclear_charge, 48);
  EXPECT_EQ(mol->n_electrons, 48);

  basis_json["atom_ecp_electrons"] = std::vector<int>({28, 0});
  EXPECT_NO_THROW(BasisSet::from_serialized_json(mol, basis_json));
  EXPECT_EQ(mol->atomic_charges, std::vector<uint64_t>({19, 1}));
  EXPECT_EQ(mol->total_nuclear_charge, 20);
  EXPECT_EQ(mol->n_electrons, 20);
}

TEST(AtomGuessTest, RejectsInsufficientShellsForPerAtomEcpCounts) {
  auto mol = std::make_shared<Molecule>();
  mol->atomic_nums = {47, 47};
  mol->n_atoms = 2;
  mol->atomic_charges = {47, 19};
  mol->total_nuclear_charge = 66;
  mol->n_electrons = 66;
  mol->coords = {{{0.0, 0.0, 0.0}}, {{5.0, 0.0, 0.0}}};

  auto standard_basis =
      BasisSet::from_database_json(mol, "lanl2dz", BasisMode::RAW, true, false);
  auto mixed_basis = std::make_shared<BasisSet>(
      mol, standard_basis->shells, std::vector<Shell>{},
      std::vector<int>({0, 28}), BasisMode::RAW, true, false);
  mixed_basis->name = "custom_mixed_ecp_basis";

  int n = mixed_basis->num_atomic_orbitals;
  RowMajorMatrix density = RowMajorMatrix::Zero(n, n);
  EXPECT_THROW(atom_guess(*mixed_basis, *mol, density.data()),
               std::runtime_error);
}

// Empty shell lists and per-atom missing shells must be rejected at
// construction time: libint2::Engine segfaults when compute_shell_pairs
// receives an empty basis (max_l == -1), and native SCF guesses (ASAHF/SOAD)
// assume every atom in mol->n_atoms has at least one basis shell.
TEST(AtomGuessTest, RejectsAtomWithZeroShells) {
  // Guard directly against calling libint2::Engine on an empty shell list.
  EXPECT_THROW(OneBodyIntegral::compute_shell_pairs({}), std::invalid_argument);

  auto mol = std::make_shared<Molecule>();
  mol->atomic_nums = {19, 6};
  mol->n_atoms = 2;
  mol->atomic_charges = {19, 6};
  mol->total_nuclear_charge = 25;
  mol->n_electrons = 24;
  mol->charge = 1;
  mol->multiplicity = 1;
  mol->coords = {{{0.0, 0.0, 0.0}}, {{0.0, 0.0, 4.0}}};

  // Build shells only for atom 1 (C), leaving atom 0 (K) with zero shells.
  auto c_mol = std::make_shared<Molecule>();
  c_mol->atomic_nums = {6};
  c_mol->n_atoms = 1;
  c_mol->atomic_charges = {6};
  c_mol->total_nuclear_charge = 6;
  c_mol->n_electrons = 6;
  c_mol->coords = {{{0.0, 0.0, 4.0}}};
  auto c_basis = BasisSet::from_database_json(c_mol, "cc-pvdz", BasisMode::RAW,
                                              true, false);
  auto shells = c_basis->shells;
  for (auto& shell : shells) {
    shell.atom_index = 1;
  }
  // BasisSet construction must reject the uncovered K atom instead of allowing
  // an incomplete basis into SCF/initial-guess routines.
  EXPECT_THROW(BasisSet(mol, shells, std::vector<Shell>{},
                        std::vector<int>({0, 0}), BasisMode::RAW, true, false),
               std::invalid_argument);
}

TEST(AtomGuessTest, CompareWithFileGuess) {
  std::vector<std::shared_ptr<Molecule>> molecules = {make_bf(), make_o2()};
  std::vector<std::string> basis_names = {"sto-3g", "def2-svp", "cc-pvdz"};
  for (const auto& mol : molecules) {
    for (const auto& basis_name : basis_names) {
      // Create basis set with standard name
      auto basis_from_file = BasisSet::from_database_json(
          mol, basis_name, BasisMode::PSI4, true, false);
      int N = basis_from_file->num_atomic_orbitals;
      RowMajorMatrix D_from_file = RowMajorMatrix::Zero(N, N);
      atom_guess(*basis_from_file, *mol, D_from_file.data());

      // Create identical basis set but with a custom name
      auto basis_generated = BasisSet::from_database_json(
          mol, basis_name, BasisMode::PSI4, true, false);
      basis_generated->name = "custom_basis_for_testing";
      RowMajorMatrix D_generated = RowMajorMatrix::Zero(N, N);
      atom_guess(*basis_generated, *mol, D_generated.data());

      auto config = SCFConfig();
      double conv_thresh = config.scf_algorithm.density_threshold;

      // Compare the two density matrices - they should be essentially identical
      EXPECT_TRUE(D_from_file.isApprox(D_generated, conv_thresh))
          << "Density matrix from file differs from generated density matrix "
          << "for basis " << basis_name << std::endl;
    }
  }
}

TEST(AtomGuessTest, MismatchedFileGuessFallsBackToGeneratedGuess) {
  auto mol = make_o2();
  double conv_thresh = SCFConfig().scf_algorithm.density_threshold;
  auto basis =
      BasisSet::from_database_json(mol, "sto-3g", BasisMode::PSI4, true, false);
  int N = basis->num_atomic_orbitals;
  basis->name = "custom_basis_for_testing";
  RowMajorMatrix D_generated = RowMajorMatrix::Zero(N, N);
  atom_guess(*basis, *mol, D_generated.data());

  // The def2-svp guess blocks are larger than these sto-3g shells.
  basis->name = "def2-svp";
  RowMajorMatrix D_mismatched = RowMajorMatrix::Zero(N, N);
  atom_guess(*basis, *mol, D_mismatched.data());
  EXPECT_TRUE(D_mismatched.isApprox(D_generated, conv_thresh));
}

TEST(AtomGuessTest, UnreadableArchiveFallsBackToGeneratedGuess) {
  auto mol = make_o2();
  double conv_thresh = SCFConfig().scf_algorithm.density_threshold;
  auto basis =
      BasisSet::from_database_json(mol, "sto-3g", BasisMode::PSI4, true, false);
  int N = basis->num_atomic_orbitals;
  basis->name = "custom_basis_for_testing";
  RowMajorMatrix D_generated = RowMajorMatrix::Zero(N, N);
  atom_guess(*basis, *mol, D_generated.data());

  const auto original = QDKChemistryConfig::get_resources_dir();
  struct RestoreResources {
    std::filesystem::path path;
    ~RestoreResources() { QDKChemistryConfig::set_resources_dir(path); }
  } restore{original};
  // The archive exists, so it selects the precomputed guess, but tar cannot
  // read it.
  const auto resources =
      std::filesystem::temp_directory_path() / "unreadable_resources";
  std::filesystem::create_directories(resources / "compressed");
  std::ofstream(resources / "compressed" / "sto-3g.tar.gz") << "not an archive";
  QDKChemistryConfig::set_resources_dir(resources);
  ASSERT_TRUE(qdk::chemistry::utils::BasisArchive::exists("sto-3g"));
  EXPECT_THROW(qdk::chemistry::utils::BasisArchive("sto-3g"),
               std::runtime_error);

  basis->name = "sto-3g";
  RowMajorMatrix D_fallback = RowMajorMatrix::Zero(N, N);
  EXPECT_NO_THROW(atom_guess(*basis, *mol, D_fallback.data()));
  EXPECT_TRUE(D_fallback.isApprox(D_generated, conv_thresh));
}

//==============================================================================
// BLAS thread control tests
//==============================================================================

TEST(BlasThreadsTest, ReportedCountIsSane) {
  using namespace qdk::chemistry::scf::util;

  // 0 is legal (macOS Accelerate exposes no thread-count API); the guard then
  // degrades to a no-op.
  EXPECT_GE(blas_get_num_threads(), 0);
}

TEST(BlasThreadsTest, ScopedGuardPinsAndRestores) {
  using namespace qdk::chemistry::scf::util;

  const int original = blas_get_num_threads();
  if (original == 0) {
    GTEST_SKIP() << "No BLAS thread-control API available";
  }
  ASSERT_GT(original, 0);

  {
    ScopedBlasThreads guard;
    EXPECT_TRUE(guard.active());
    EXPECT_EQ(blas_get_num_threads(), 1);

    // Nested guards must not restore the count early.
    {
      ScopedBlasThreads nested;
      EXPECT_EQ(blas_get_num_threads(), 1);
    }
    EXPECT_EQ(blas_get_num_threads(), 1);
  }

  EXPECT_EQ(blas_get_num_threads(), original);
}

TEST(BlasThreadsTest, SetRoundTrips) {
  using namespace qdk::chemistry::scf::util;

  const int original = blas_get_num_threads();
  if (original == 0) {
    GTEST_SKIP() << "No BLAS thread-control API available";
  }

  blas_set_num_threads(1);
  EXPECT_EQ(blas_get_num_threads(), 1);

  // Nonsense counts are ignored rather than passed to the backend.
  blas_set_num_threads(0);
  EXPECT_EQ(blas_get_num_threads(), 1);

  blas_set_num_threads(original);
  EXPECT_EQ(blas_get_num_threads(), original);
}
