// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <H5Cpp.h>
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdint>
#include <qdk/chemistry/data/basis_set.hpp>
#include <qdk/chemistry/data/configuration.hpp>
#include <qdk/chemistry/data/configuration_set.hpp>
#include <qdk/chemistry/data/orbitals.hpp>
#include <qdk/chemistry/data/settings.hpp>
#include <qdk/chemistry/data/structure.hpp>
#include <qdk/chemistry/data/symmetry/symmetry.hpp>
#include <qdk/chemistry/data/tapering.hpp>
#include <qdk/chemistry/data/wavefunction.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "qdk/chemistry/data/hdf5_serialization.hpp"
#include "ut_common.hpp"

using namespace qdk::chemistry::data;

// Loaders reject datasets and attributes without the expected shape or type.
class Hdf5ExtentsTest : public ::testing::Test {
 protected:
  using Dims = std::vector<hsize_t>;

  static H5::H5File in_memory_file() {
    H5::FileAccPropList properties;
    properties.setCore(65536, false);
    return H5::H5File("hdf5-extents.h5", H5F_ACC_TRUNC,
                      H5::FileCreatPropList::DEFAULT, properties);
  }

  static H5::DataSpace space(const Dims& dims) {
    return dims.empty()
               ? H5::DataSpace(H5S_SCALAR)
               : H5::DataSpace(static_cast<int>(dims.size()), dims.data());
  }

  // Stores the elements of a dataset again, repeated to fill other extents.
  static void reshape(H5::Group& group, const std::string& name,
                      const Dims& dims) {
    const auto dataset = group.openDataSet(name);
    const auto type = dataset.getDataType();
    std::vector<char> stored(dataset.getInMemDataSize());
    dataset.read(stored.data(), type);
    std::vector<char> values(type.getSize() *
                             space(dims).getSimpleExtentNpoints());
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = stored[i % stored.size()];
    }
    group.unlink(name);
    group.createDataSet(name, type, space(dims)).write(values.data(), type);
    // Frees the text of variable-length strings.
    H5::DataSet::vlenReclaim(stored.data(), type, dataset.getSpace());
  }

  // Loads `value` after `alter` has changed its serialized group.
  template <class T, class Alter>
  void expect_rejected(const T& value, const Alter& alter) {
    auto group = file.createGroup(std::to_string(num_groups++));
    value.to_hdf5(group);
    ASSERT_NO_THROW(T::from_hdf5(group));
    alter(group);
    EXPECT_THROW(T::from_hdf5(group), std::runtime_error);
  }

  template <class T>
  void expect_rejected(const T& value, const std::string& name,
                       const Dims& dims) {
    SCOPED_TRACE(name + " with rank " + std::to_string(dims.size()));
    expect_rejected(value,
                    [&](H5::Group& group) { reshape(group, name, dims); });
  }

  H5::H5File file = in_memory_file();
  int num_groups = 0;
};

TEST_F(Hdf5ExtentsTest, LoadersRequireTheExpectedRank) {
  const Dims highest_rank(H5S_MAX_RANK, 1);
  for (const auto& dims :
       {Dims{}, Dims{2}, Dims{2, 2}, Dims{2, 2, 2}, highest_rank}) {
    SCOPED_TRACE("rank " + std::to_string(dims.size()));
    file.createDataSet("x", H5::PredType::NATIVE_DOUBLE, space(dims));
    if (dims.size() != 1) {
      EXPECT_THROW(load_vector_from_hdf5(file, "x"), std::runtime_error);
      EXPECT_THROW(load_vector_from_group(file, "x"), std::runtime_error);
      EXPECT_THROW(load_size_vector_from_group(file, "x"), std::runtime_error);
      EXPECT_THROW(load_std_vector_from_hdf5<double>(file, "x"),
                   std::runtime_error);
      EXPECT_THROW(load_std_vector_from_group<double>(file, "x"),
                   std::runtime_error);
    }
    if (dims.size() != 2) {
      EXPECT_THROW(load_matrix_from_hdf5(file, "x"), std::runtime_error);
      EXPECT_THROW(load_matrix_from_group(file, "x"), std::runtime_error);
      for (const bool is_complex : {false, true}) {
        EXPECT_THROW(load_matrix_variant_from_group(file, "x", is_complex),
                     std::runtime_error);
      }
    }
    file.unlink("x");
  }
}

TEST_F(Hdf5ExtentsTest, ExtentsRejectTooManyElements) {
  // Unwritten chunks are not stored, so the file stays small.
  const Dims dims(2, hsize_t{1} << 32), chunk(2, 1);
  H5::DSetCreatPropList chunked;
  chunked.setChunk(2, chunk.data());
  const auto dataset = file.createDataSet("x", H5::PredType::NATIVE_DOUBLE,
                                          space(dims), chunked);
  EXPECT_THROW(hdf5::get_dataset_extents(dataset, 2), std::runtime_error);
}

TEST_F(Hdf5ExtentsTest, ScalarsHoldExactlyOneElement) {
  const auto create = [&](const std::string& name,
                          const H5::DataSpace& extent) {
    file.createAttribute(name, H5::PredType::NATIVE_INT, extent);
    file.createDataSet(name, H5::PredType::NATIVE_INT, extent);
  };
  create("scalar", space({}));
  create("one", space({1}));
  create("none", space({0}));
  create("two", space({2}));
  create("null", H5::DataSpace(H5S_NULL));
  for (const auto* name : {"scalar", "one"}) {
    EXPECT_NO_THROW(hdf5::open_scalar_attribute(file, name)) << name;
    EXPECT_NO_THROW(hdf5::open_scalar_dataset(file, name)) << name;
  }
  for (const auto* name : {"none", "two", "null"}) {
    EXPECT_THROW(hdf5::open_scalar_attribute(file, name), std::runtime_error)
        << name;
    EXPECT_THROW(hdf5::open_scalar_dataset(file, name), std::runtime_error)
        << name;
  }
}

TEST_F(Hdf5ExtentsTest, StringsHaveAValue) {
  const H5::StrType variable(H5::PredType::C_S1, H5T_VARIABLE);
  const H5::StrType fixed(H5::PredType::C_S1, 3);
  const std::vector<std::string> expected{"a", "", "ccc"};
  const char* values[] = {"a", "", "ccc"};
  file.createDataSet("variable", variable, space({3})).write(values, variable);
  file.createDataSet("fixed", fixed, space({3})).write("a\0\0\0\0\0ccc", fixed);
  for (const auto* name : {"variable", "fixed"}) {
    EXPECT_EQ(hdf5::load_strings(file.openDataSet(name)), expected) << name;
  }
  file.createAttribute("empty", variable, space({}))
      .write(variable, values + 1);
  EXPECT_NO_THROW(hdf5::open_scalar_attribute(file, "empty"));

  // A variable-length string without a value is not an empty string.
  file.createAttribute("unset", variable, space({}));
  file.createDataSet("unset", variable, space({}));
  file.createDataSet("number", H5::PredType::NATIVE_INT, space({}));
  EXPECT_THROW(hdf5::open_scalar_attribute(file, "unset"), std::runtime_error);
  for (const auto* name : {"unset", "number", "variable"}) {
    EXPECT_THROW(hdf5::load_string_from_group(file, name), std::runtime_error)
        << name;
  }
}

TEST_F(Hdf5ExtentsTest, ComplexLoadersRequireRealAndImaginaryParts) {
  const auto create = [&](const std::string& name,
                          const std::vector<std::string>& members) {
    H5::CompType type(members.size() * sizeof(double));
    for (std::size_t i = 0; i < members.size(); ++i) {
      type.insertMember(members[i], i * sizeof(double),
                        H5::PredType::NATIVE_DOUBLE);
    }
    file.createDataSet(name, type, space({2, 2}));
  };
  create("complex", {"r", "i"});
  create("renamed", {"real", "imag"});
  create("partial", {"r"});
  EXPECT_NO_THROW(load_vector_variant_from_group(file, "complex", true));
  EXPECT_NO_THROW(load_matrix_variant_from_group(file, "complex", true));
  for (const auto* name : {"renamed", "partial"}) {
    EXPECT_THROW(load_vector_variant_from_group(file, name, true),
                 std::runtime_error)
        << name;
    EXPECT_THROW(load_matrix_variant_from_group(file, name, true),
                 std::runtime_error)
        << name;
  }
}

TEST_F(Hdf5ExtentsTest, StructureRejectsMismatchedExtents) {
  const auto structure = testing::create_water_structure();
  expect_rejected(*structure, "coordinates", {3, 3, 2});
  for (const auto* name : {"elements", "masses", "nuclear_charges"}) {
    // One element per atom, in one dimension.
    for (const auto& dims : {Dims{}, Dims{2}, Dims{4}, Dims{3, 2}}) {
      expect_rejected(*structure, name, dims);
    }
  }
  for (const hsize_t count : {0, 64}) {
    for (const auto* name : {"num_atoms", "version"}) {
      SCOPED_TRACE(std::string(name) + " x" + std::to_string(count));
      expect_rejected(*structure, [&](H5::Group& group) {
        const auto type = group.openAttribute(name).getDataType();
        group.removeAttr(name);
        group.createAttribute(name, type, space({count}));
      });
    }
  }
}

TEST_F(Hdf5ExtentsTest, BasisSetRejectsMismatchedExtents) {
  const Structure structure(std::vector<Eigen::Vector3d>{{0.0, 0.0, 0.0}},
                            std::vector<std::string>{"Ag"});
  const std::vector<Shell> shells = {
      Shell(0, OrbitalType::S, std::vector{2.0, 1.0}, std::vector{0.5, 0.5}),
      Shell(0, OrbitalType::P, std::vector{1.0}, std::vector{1.0})};
  const std::vector<Shell> ecp_shells = {
      Shell(0, OrbitalType::S, std::vector{2.0, 1.0}, std::vector{0.5, 0.5},
            std::vector{2, 2}),
      Shell(0, OrbitalType::P, std::vector{1.0}, std::vector{1.0},
            std::vector{2})};
  const BasisSet basis("basis", shells, "ecp", ecp_shells, {28}, structure);

  // Two shells with three primitives in total.
  for (const std::string group : {"shells/", "ecp_shells/"}) {
    for (const auto* name :
         {"atom_indices", "orbital_types", "num_primitives"}) {
      for (const auto& dims : {Dims{1}, Dims{3}, Dims{2, 2}}) {
        expect_rejected(basis, group + name, dims);
      }
    }
    for (const auto* name : {"exponents", "coefficients"}) {
      for (const auto& dims : {Dims{2}, Dims{4}, Dims{3, 2}}) {
        expect_rejected(basis, group + name, dims);
      }
    }
    // Shells must not claim primitives beyond the stored ones.
    expect_rejected(basis, [&](H5::Group& root) {
      reshape(root, group + "exponents", {2});
      reshape(root, group + "coefficients", {2});
      if (root.nameExists(group + "rpowers")) {
        reshape(root, group + "rpowers", {2});
      }
    });
  }
  for (const auto& dims : {Dims{2}, Dims{4}, Dims{3, 2}}) {
    expect_rejected(basis, "ecp_shells/rpowers", dims);
  }
  expect_rejected(basis, "ecp_electrons", {1, 2});
}

TEST_F(Hdf5ExtentsTest, OrbitalsRejectInvalidOptionalData) {
  const auto orbitals = testing::create_test_orbitals(4, 4);
  const auto active = testing::with_active_space(orbitals, {1, 2}, {0, 3});
  const ModelOrbitals model(testing::restricted_index_set(4, {1, 2}),
                            testing::restricted_index_set(4, {0, 3}));
  for (const auto* name :
       {"active_space_indices_alpha", "active_space_indices_beta",
        "inactive_space_indices_alpha", "inactive_space_indices_beta"}) {
    expect_rejected(*active, name, {1, 2});
    expect_rejected(model, name, {1, 2});
  }
  expect_rejected(*testing::with_active_space(orbitals, {}, {}),
                  "active_space_is_empty", {2});
  expect_rejected(*orbitals, "basis_set/shells/exponents", {1, 2});
}

TEST_F(Hdf5ExtentsTest, OtherTypesRejectMismatchedExtents) {
  const auto configuration = Configuration::from_spin_half_string("2ud0");
  expect_rejected(configuration, "configuration", {1, 2});
  const ConfigurationSet configurations(std::vector{configuration},
                                        testing::create_test_orbitals(4, 4),
                                        Wavefunction::DEFAULT_SECTOR);
  expect_rejected(configurations, "configurations", {1, 1, 2});
  const TaperingSpecification tapering({1, 3}, {1, -1});
  expect_rejected(tapering, "qubit_indices", {2, 2});
  expect_rejected(tapering, "eigenvalues", {2, 2});
  const auto orbitals = testing::create_test_orbitals();
  expect_rejected(*orbitals, "metadata/is_restricted", {2});
  expect_rejected(*orbitals->coefficients(), "symmetry_blocked_tensor_metadata",
                  {2});
  expect_rejected(ModelOrbitals(3), "metadata/num_orbitals", {2});
  expect_rejected(SymmetryProduct({axes::spin(1, true)}), "data", {2});
}

TEST_F(Hdf5ExtentsTest, SettingsRejectMismatchedExtents) {
  struct TestSettings : Settings {
    TestSettings() {
      set_default("ints", std::vector<std::int64_t>{1, 2}, "Two integers");
      set_default("flag", true);
      set_default("solver", AlgorithmRef("scf_solver", "qdk"));
    }
  };
  const TestSettings settings;
  expect_rejected(settings, "ints", {2, 2});
  expect_rejected(settings, "_descriptions/ints", {2});
  expect_rejected(settings, "_documented/ints", {2});
  expect_rejected(settings, [&](H5::Group& group) {
    group.createGroup("_limits").createDataSet(
        "ints", H5::PredType::NATIVE_INT64, space({2, 2}));
  });

  // These attributes mark a boolean and a nested algorithm.
  const H5::StrType marker(H5::PredType::C_S1, 5);
  expect_rejected(settings, [&](H5::Group& group) {
    group.unlink("flag");
    group.createDataSet("flag", H5::PredType::NATIVE_INT, space({2}))
        .createAttribute("type", marker, space({}))
        .write(marker, "bool");
  });
  expect_rejected(settings, [&](H5::Group& group) {
    auto solver = group.openGroup("solver");
    solver.removeAttr("__type__");
    solver.createAttribute("__type__", marker, space({2}));
  });
}
