// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "hdf5_serialization.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <qdk/chemistry/utils/logger.hpp>
#include <set>
#include <stdexcept>
#include <variant>

namespace qdk::chemistry::data {

namespace detail {

// Complex numbers are stored as a compound with the members "r" and "i".
static bool holds_complex_numbers(const H5::DataSet& dataset) {
  if (dataset.getTypeClass() != H5T_COMPOUND) return false;
  const H5::CompType type = dataset.getCompType();
  std::set<std::string> members;
  for (int i = 0; i < type.getNmembers(); ++i) {
    members.insert(type.getMemberName(i));
  }
  return members.contains("r") && members.contains("i");
}

}  // namespace detail

namespace hdf5 {

std::vector<hsize_t> get_dataset_extents(const H5::DataSet& dataset, int rank) {
  QDK_LOG_TRACE_ENTERING();
  const H5::DataSpace dataspace = dataset.getSpace();
  if (dataspace.getSimpleExtentNdims() != rank) {
    throw std::runtime_error("HDF5 dataset '" + dataset.getObjName() +
                             "' must have rank " + std::to_string(rank));
  }
  std::vector<hsize_t> extents(rank);
  dataspace.getSimpleExtentDims(extents.data());

  constexpr hsize_t max_size = std::numeric_limits<std::ptrdiff_t>::max();
  hsize_t size = 1;
  for (const hsize_t extent : extents) {
    if (extent > max_size / std::max<hsize_t>(size, 1)) {
      throw std::runtime_error("HDF5 dataset '" + dataset.getObjName() +
                               "' is too large");
    }
    size *= extent;
  }
  return extents;
}

H5::Attribute open_scalar_attribute(const H5::H5Object& object,
                                    const std::string& attribute_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::Attribute attribute = object.openAttribute(attribute_name);
  bool has_value = attribute.getSpace().getSimpleExtentNpoints() == 1;
  if (has_value && attribute.getDataType().isVariableStr()) {
    // A string that was never set reads as a null pointer
    char* text = nullptr;
    attribute.read(attribute.getDataType(), &text);
    has_value = text != nullptr;
    std::free(text);
  }
  if (!has_value) {
    throw std::runtime_error("HDF5 attribute '" + attribute_name +
                             "' must hold exactly one value");
  }
  return attribute;
}

H5::DataSet open_scalar_dataset(const H5::Group& group,
                                const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = group.openDataSet(dataset_name);
  if (dataset.getSpace().getSimpleExtentNpoints() != 1) {
    throw std::runtime_error("HDF5 dataset '" + dataset_name +
                             "' must hold exactly one element");
  }
  return dataset;
}

std::vector<std::string> load_strings(const H5::DataSet& dataset) {
  QDK_LOG_TRACE_ENTERING();
  if (dataset.getTypeClass() != H5T_STRING) {
    throw std::runtime_error("HDF5 dataset '" + dataset.getObjName() +
                             "' must hold strings");
  }
  const H5::DataType type = dataset.getDataType();
  const size_t count = dataset.getSpace().getSimpleExtentNpoints();
  std::vector<std::string> strings;
  if (type.isVariableStr()) {
    std::vector<char*> texts(count);
    dataset.read(texts.data(), type);
    bool all_set = true;
    for (char* text : texts) {
      // A string that was never set reads as a null pointer
      all_set = all_set && text != nullptr;
      strings.emplace_back(text != nullptr ? text : "");
      std::free(text);
    }
    if (!all_set) {
      throw std::runtime_error("HDF5 dataset '" + dataset.getObjName() +
                               "' has a string that was never set");
    }
  } else {
    const size_t length = type.getSize();
    if (count > std::numeric_limits<std::ptrdiff_t>::max() /
                    std::max<size_t>(length, 1)) {
      throw std::runtime_error("HDF5 dataset '" + dataset.getObjName() +
                               "' is too large");
    }
    std::vector<char> text(count * length);
    dataset.read(text.data(), type);
    for (size_t i = 0; i < count; ++i) {
      const auto begin = text.begin() + i * length;
      strings.emplace_back(begin, std::find(begin, begin + length, '\0'));
    }
  }
  return strings;
}

std::string load_string_from_group(const H5::Group& group,
                                   const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  return load_strings(open_scalar_dataset(group, dataset_name)).front();
}

}  // namespace hdf5

void save_matrix_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                         const Eigen::MatrixXd& matrix) {
  QDK_LOG_TRACE_ENTERING();
  hsize_t dims[2] = {static_cast<hsize_t>(matrix.rows()),
                     static_cast<hsize_t>(matrix.cols())};
  H5::DataSpace dataspace(2, dims);
  H5::DataSet dataset =
      file.createDataSet(dataset_name, H5::PredType::NATIVE_DOUBLE, dataspace);
  dataset.write(matrix.data(), H5::PredType::NATIVE_DOUBLE);
}

void save_vector_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                         const Eigen::VectorXd& vector) {
  QDK_LOG_TRACE_ENTERING();
  hsize_t dims[1] = {static_cast<hsize_t>(vector.size())};
  H5::DataSpace dataspace(1, dims);
  H5::DataSet dataset =
      file.createDataSet(dataset_name, H5::PredType::NATIVE_DOUBLE, dataspace);
  dataset.write(vector.data(), H5::PredType::NATIVE_DOUBLE);
}

Eigen::MatrixXd load_matrix_from_hdf5(H5::H5File& file,
                                      const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = file.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 2);
  Eigen::MatrixXd matrix(dims[0], dims[1]);
  dataset.read(matrix.data(), H5::PredType::NATIVE_DOUBLE);
  return matrix;
}

Eigen::VectorXd load_vector_from_hdf5(H5::H5File& file,
                                      const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = file.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 1);
  Eigen::VectorXd vector(dims[0]);
  dataset.read(vector.data(), H5::PredType::NATIVE_DOUBLE);
  return vector;
}

VectorVariant load_vector_variant_from_group(H5::Group& grp,
                                             const std::string& name,
                                             bool is_complex) {
  QDK_LOG_TRACE_ENTERING();
  VectorVariant vec_var;
  if (grp.nameExists(name)) {
    if (is_complex) {
      H5::DataSet dataset = grp.openDataSet(name);
      H5::DataSpace dataspace = dataset.getSpace();
      hsize_t dim = dataspace.getSimpleExtentNpoints();

      if (!detail::holds_complex_numbers(dataset)) {
        throw std::runtime_error(
            "Expected complex compound type in HDF5 "
            "dataset. Error reading dataset: " +
            name);
      }

      H5::CompType complex_type(sizeof(std::complex<double>));
      complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
      complex_type.insertMember("i", sizeof(double),
                                H5::PredType::NATIVE_DOUBLE);

      Eigen::VectorXcd vec_c(dim);
      dataset.read(vec_c.data(), complex_type);
      vec_var = vec_c;
    } else {
      H5::DataSet dataset = grp.openDataSet(name);
      H5::DataSpace dataspace = dataset.getSpace();
      hsize_t dim = dataspace.getSimpleExtentNpoints();

      Eigen::VectorXd vec_r(dim);
      dataset.read(vec_r.data(), H5::PredType::NATIVE_DOUBLE);
      vec_var = vec_r;
    }
  } else {
    throw std::runtime_error("Dataset not found in HDF5 group: " + name);
  }
  return vec_var;
}

MatrixVariant load_matrix_variant_from_group(H5::Group& grp,
                                             const std::string& name,
                                             bool is_complex) {
  MatrixVariant matrix_var;
  if (grp.nameExists(name)) {
    if (is_complex) {
      H5::DataSet dataset = grp.openDataSet(name);
      const auto dims = hdf5::get_dataset_extents(dataset, 2);

      if (!detail::holds_complex_numbers(dataset)) {
        throw std::runtime_error(
            "Expected complex compound type in HDF5 coefficients "
            "dataset. Error reading dataset: " +
            name);
      }

      H5::CompType complex_type(sizeof(std::complex<double>));
      complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
      complex_type.insertMember("i", sizeof(double),
                                H5::PredType::NATIVE_DOUBLE);

      Eigen::MatrixXcd matrix_c(dims[0], dims[1]);
      dataset.read(matrix_c.data(), complex_type);
      matrix_var = matrix_c;
    } else {
      H5::DataSet dataset = grp.openDataSet(name);
      const auto dims = hdf5::get_dataset_extents(dataset, 2);

      Eigen::MatrixXd matrix_r(dims[0], dims[1]);
      dataset.read(matrix_r.data(), H5::PredType::NATIVE_DOUBLE);
      matrix_var = matrix_r;
    }
  } else {
    throw std::runtime_error("Dataset not found in HDF5 group: " + name);
  }
  return matrix_var;
}

bool dataset_exists(H5::H5File& file, const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  try {
    H5::DataSet dataset = file.openDataSet(dataset_name);
    return true;
  } catch (const H5::Exception&) {
    return false;
  }
}

bool group_exists(H5::H5File& file, const std::string& group_name) {
  QDK_LOG_TRACE_ENTERING();
  try {
    H5::Group group = file.openGroup(group_name);
    return true;
  } catch (const H5::Exception&) {
    return false;
  }
}

void save_matrix_to_group(H5::Group& group, const std::string& dataset_name,
                          const Eigen::MatrixXd& matrix) {
  QDK_LOG_TRACE_ENTERING();
  hsize_t dims[2] = {static_cast<hsize_t>(matrix.rows()),
                     static_cast<hsize_t>(matrix.cols())};
  H5::DataSpace dataspace(2, dims);
  H5::DataSet dataset =
      group.createDataSet(dataset_name, H5::PredType::NATIVE_DOUBLE, dataspace);
  dataset.write(matrix.data(), H5::PredType::NATIVE_DOUBLE);
}

void save_vector_to_group(H5::Group& group, const std::string& dataset_name,
                          const Eigen::VectorXd& vector) {
  QDK_LOG_TRACE_ENTERING();
  hsize_t dims[1] = {static_cast<hsize_t>(vector.size())};
  H5::DataSpace dataspace(1, dims);
  H5::DataSet dataset =
      group.createDataSet(dataset_name, H5::PredType::NATIVE_DOUBLE, dataspace);
  dataset.write(vector.data(), H5::PredType::NATIVE_DOUBLE);
}

void save_vector_to_group(H5::Group& group, const std::string& dataset_name,
                          const std::vector<size_t>& vector) {
  QDK_LOG_TRACE_ENTERING();
  hsize_t dims[1] = {vector.size()};
  H5::DataSpace dataspace(1, dims);
  // Windows LLP64: unsigned long is 4 bytes, so use a fixed-width type.
  static_assert(sizeof(size_t) == 8);
  H5::DataSet dataset =
      group.createDataSet(dataset_name, H5::PredType::NATIVE_UINT64, dataspace);
  if (!vector.empty()) {
    dataset.write(vector.data(), H5::PredType::NATIVE_UINT64);
  }
}

Eigen::MatrixXd load_matrix_from_group(H5::Group& group,
                                       const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = group.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 2);
  Eigen::MatrixXd matrix(dims[0], dims[1]);
  dataset.read(matrix.data(), H5::PredType::NATIVE_DOUBLE);
  return matrix;
}

Eigen::VectorXd load_vector_from_group(H5::Group& group,
                                       const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = group.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 1);
  Eigen::VectorXd vector(dims[0]);
  dataset.read(vector.data(), H5::PredType::NATIVE_DOUBLE);
  return vector;
}

std::vector<size_t> load_size_vector_from_group(
    H5::Group& group, const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  H5::DataSet dataset = group.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 1);
  std::vector<size_t> vector(dims[0]);
  static_assert(sizeof(size_t) == 8);
  if (!vector.empty()) {
    dataset.read(vector.data(), H5::PredType::NATIVE_UINT64);
  }
  return vector;
}

bool dataset_exists_in_group(H5::Group& group,
                             const std::string& dataset_name) {
  QDK_LOG_TRACE_ENTERING();
  return group.nameExists(dataset_name);
}

bool group_exists_in_group(H5::Group& group, const std::string& group_name) {
  QDK_LOG_TRACE_ENTERING();
  return group.nameExists(group_name);
}

void write_vector_to_hdf5(H5::Group& grp, const std::string& name,
                          const std::shared_ptr<VectorVariant>& vec,
                          bool is_complex) {
  QDK_LOG_TRACE_ENTERING();
  if (vec) {
    if (is_complex) {
      const auto& data = std::get<Eigen::VectorXcd>(*vec);
      hsize_t dim = data.size();
      H5::DataSpace dataspace(1, &dim);

      H5::CompType complex_type(sizeof(std::complex<double>));
      complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
      complex_type.insertMember("i", sizeof(double),
                                H5::PredType::NATIVE_DOUBLE);

      H5::DataSet dataset = grp.createDataSet(name, complex_type, dataspace);
      dataset.write(data.data(), complex_type);
    } else {
      const auto& data = std::get<Eigen::VectorXd>(*vec);
      hsize_t dim = data.size();
      H5::DataSpace dataspace(1, &dim);

      H5::DataSet dataset =
          grp.createDataSet(name, H5::PredType::NATIVE_DOUBLE, dataspace);
      dataset.write(data.data(), H5::PredType::NATIVE_DOUBLE);
    }
  }
}

void save_matrix_variant_to_group(
    bool is_complex, const std::shared_ptr<MatrixVariant>& matrix_variant,
    H5::Group& group, const std::string& storage_name) {
  // complex
  if (is_complex) {
    const auto& matrix_complex = std::get<Eigen::MatrixXcd>(*matrix_variant);
    hsize_t matrix_dims[2] = {static_cast<hsize_t>(matrix_complex.rows()),
                              static_cast<hsize_t>(matrix_complex.cols())};
    H5::DataSpace matrix_space(2, matrix_dims);

    H5::CompType complex_type(sizeof(std::complex<double>));
    complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
    complex_type.insertMember("i", sizeof(double), H5::PredType::NATIVE_DOUBLE);
    H5::DataSet complex_dataset =
        group.createDataSet(storage_name, complex_type, matrix_space);
    // Write directly from Eigen's memory layout without copying
    complex_dataset.write(matrix_complex.data(), complex_type);
  }
  // real
  else {
    const auto& matrix_real = std::get<Eigen::MatrixXd>(*matrix_variant);
    hsize_t matrix_dims[2] = {static_cast<hsize_t>(matrix_real.rows()),
                              static_cast<hsize_t>(matrix_real.cols())};
    H5::DataSpace matrix_space(2, matrix_dims);
    H5::DataSet real_dataset = group.createDataSet(
        storage_name, H5::PredType::NATIVE_DOUBLE, matrix_space);
    // Write directly from Eigen's memory without copying
    real_dataset.write(matrix_real.data(), H5::PredType::NATIVE_DOUBLE);
  }
}

void save_vector_variant_to_group(
    bool is_complex, const std::shared_ptr<VectorVariant>& vector_variant,
    H5::Group& group, const std::string& storage_name) {
  // complex
  if (is_complex) {
    const auto& vector_complex = std::get<Eigen::VectorXcd>(*vector_variant);
    hsize_t vector_dims = vector_complex.size();
    H5::DataSpace vector_space(1, &vector_dims);

    H5::CompType complex_type(sizeof(std::complex<double>));
    complex_type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
    complex_type.insertMember("i", sizeof(double), H5::PredType::NATIVE_DOUBLE);
    H5::DataSet complex_dataset =
        group.createDataSet(storage_name, complex_type, vector_space);
    // Write directly from Eigen's memory layout without copying
    complex_dataset.write(vector_complex.data(), complex_type);
  }
  // real
  else {
    const auto& vector_real = std::get<Eigen::VectorXd>(*vector_variant);
    hsize_t vector_dims = vector_real.size();
    H5::DataSpace vector_space(1, &vector_dims);
    H5::DataSet real_dataset = group.createDataSet(
        storage_name, H5::PredType::NATIVE_DOUBLE, vector_space);
    // Write directly from Eigen's memory without copying
    real_dataset.write(vector_real.data(), H5::PredType::NATIVE_DOUBLE);
  }
}

void save_matrix_variant_to_group_with_complex_attr(
    const std::shared_ptr<MatrixVariant>& matrix_variant, H5::Group& group,
    const std::string& storage_name, const std::string& complex_attr_name) {
  bool is_complex = std::holds_alternative<Eigen::MatrixXcd>(*matrix_variant);
  H5::Attribute attr = group.createAttribute(
      complex_attr_name, H5::PredType::NATIVE_HBOOL, H5::DataSpace(H5S_SCALAR));
  save_matrix_variant_to_group(is_complex, matrix_variant, group, storage_name);
  hbool_t flag = is_complex ? 1 : 0;
  attr.write(H5::PredType::NATIVE_HBOOL, &flag);
}

void save_vector_variant_to_group_with_complex_attr(
    const std::shared_ptr<VectorVariant>& vector_variant, H5::Group& group,
    const std::string& storage_name, const std::string& complex_attr_name) {
  bool is_complex = std::holds_alternative<Eigen::VectorXcd>(*vector_variant);
  H5::Attribute attr = group.createAttribute(
      complex_attr_name, H5::PredType::NATIVE_HBOOL, H5::DataSpace(H5S_SCALAR));
  save_vector_variant_to_group(is_complex, vector_variant, group, storage_name);
  hbool_t flag = is_complex ? 1 : 0;
  attr.write(H5::PredType::NATIVE_HBOOL, &flag);
}

}  // namespace qdk::chemistry::data
