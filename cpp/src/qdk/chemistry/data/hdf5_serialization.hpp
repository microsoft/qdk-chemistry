// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once
#include <H5Cpp.h>

#include <Eigen/Dense>
#include <complex>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace qdk::chemistry::data {
using MatrixVariant = std::variant<Eigen::MatrixXd, Eigen::MatrixXcd>;
using VectorVariant = std::variant<Eigen::VectorXd, Eigen::VectorXcd>;

/**
 * @file hdf5_serialization.hpp
 * @brief HDF5 group-based serialization helpers
 *
 * This file contains helper functions for HDF5 group-based serialization of
 * various data types including Eigen matrices/vectors and STL containers.
 */

/**
 * @brief Template struct for mapping C++ types to HDF5 predefined types.
 */
template <typename T>
struct h5_pred_type;

#define DECLARE_H5_PRED_TYPE(type, pred_type) \
  template <>                                 \
  struct h5_pred_type<type> {                 \
    static auto value() { return pred_type; } \
  };

// Specializations for common types
DECLARE_H5_PRED_TYPE(int, H5::PredType::NATIVE_INT)
DECLARE_H5_PRED_TYPE(unsigned int, H5::PredType::NATIVE_UINT)
DECLARE_H5_PRED_TYPE(char, H5::PredType::NATIVE_CHAR)
DECLARE_H5_PRED_TYPE(float, H5::PredType::NATIVE_FLOAT)
DECLARE_H5_PRED_TYPE(double, H5::PredType::NATIVE_DOUBLE)

#undef DECLARE_H5_PRED_TYPE

// Access to HDF5 datasets and attributes that checks their shape first
namespace hdf5 {

/**
 * @brief Get the extents of a dataset that must have a given rank.
 * @param dataset HDF5 dataset handle
 * @param rank Required number of dimensions
 * @return Extent of each dimension, whose product fits in std::ptrdiff_t
 * @throws std::runtime_error if the dataset has another rank or is too large
 */
std::vector<hsize_t> get_dataset_extents(const H5::DataSet& dataset, int rank);

/**
 * @brief Open an attribute that must hold exactly one value.
 * @param object HDF5 group, dataset or file that owns the attribute
 * @param attribute_name Name of the attribute
 * @return Attribute handle
 * @throws std::runtime_error if the attribute does not hold one value or is a
 *         string that was never set
 */
H5::Attribute open_scalar_attribute(const H5::H5Object& object,
                                    const std::string& attribute_name);

/**
 * @brief Open a dataset that must hold exactly one element.
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Dataset handle
 * @throws std::runtime_error if the dataset does not hold one element
 */
H5::DataSet open_scalar_dataset(const H5::Group& group,
                                const std::string& dataset_name);

/**
 * @brief Load all strings of a dataset, of fixed or variable length.
 * @param dataset HDF5 dataset handle
 * @return One string per element
 * @throws std::runtime_error if the dataset does not hold strings or one of
 *         them was never set
 */
std::vector<std::string> load_strings(const H5::DataSet& dataset);

/**
 * @brief Load a single string from an HDF5 group dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Loaded string
 * @throws std::runtime_error if the dataset does not hold exactly one string
 */
std::string load_string_from_group(const H5::Group& group,
                                   const std::string& dataset_name);

}  // namespace hdf5

// Eigen matrix/vector operations with files

/**
 * @brief Save an Eigen matrix to an HDF5 file as a dataset.
 * @param file HDF5 file handle
 * @param dataset_name Name for the dataset in the HDF5 file
 * @param matrix Eigen matrix to save
 */
void save_matrix_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                         const Eigen::MatrixXd& matrix);

/**
 * @brief Save an Eigen vector to an HDF5 file as a dataset.
 * @param file HDF5 file handle
 * @param dataset_name Name for the dataset in the HDF5 file
 * @param vector Eigen vector to save
 */
void save_vector_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                         const Eigen::VectorXd& vector);

/**
 * @brief Write a vector variant (real or complex) to an HDF5 group.
 *
 * Writes either a real (VectorXd) or complex (VectorXcd) Eigen vector to
 * an HDF5 group as a dataset. For complex vectors, uses HDF5 compound type
 * with "real" and "imag" fields.
 *
 * @param grp HDF5 group handle
 * @param name Name for the dataset to create in the group
 * @param vec Shared pointer to VectorVariant containing either Eigen::VectorXd
 *            or Eigen::VectorXcd. If nullptr, no dataset is created.
 * @param is_complex If true, treats vec as complex vector; if false, as real
 * vector
 */
void write_vector_to_hdf5(H5::Group& grp, const std::string& name,
                          const std::shared_ptr<VectorVariant>& vec,
                          bool is_complex = false);

/**
 * @brief Load an Eigen matrix from an HDF5 file dataset.
 * @param file HDF5 file handle
 * @param dataset_name Name of the dataset in the HDF5 file
 * @return Loaded Eigen matrix
 * @throws std::runtime_error if the dataset is not two-dimensional
 */
Eigen::MatrixXd load_matrix_from_hdf5(H5::H5File& file,
                                      const std::string& dataset_name);

/**
 * @brief Load an Eigen vector from an HDF5 file dataset.
 * @param file HDF5 file handle
 * @param dataset_name Name of the dataset in the HDF5 file
 * @return Loaded Eigen vector
 * @throws std::runtime_error if the dataset is not one-dimensional
 */
Eigen::VectorXd load_vector_from_hdf5(H5::H5File& file,
                                      const std::string& dataset_name);

/**
 * @brief Load a vector variant (real or complex) from an HDF5 group.
 *
 * Loads either a real (VectorXd) or complex (VectorXcd) Eigen vector from
 * an HDF5 group dataset. For complex vectors, expects HDF5 compound type
 * with "real" and "imag" fields.
 *
 * @param grp HDF5 group handle
 * @param name Name of the dataset in the group
 * @param is_complex If true, loads as complex vector; if false, loads as real
 * vector
 * @return VectorVariant containing either Eigen::VectorXd or Eigen::VectorXcd
 * @throws std::runtime_error if dataset not found or has incorrect format
 */
VectorVariant load_vector_variant_from_group(H5::Group& grp,
                                             const std::string& name,
                                             bool is_complex = false);

/**
 * @brief Load a matrix variant (real or complex) from an HDF5 group.
 *
 * Loads either a matrix (MatrixXd) or complex (MatrixXcd) Eigen matrix from
 * an HDF5 group dataset. For complex matrices, expects HDF5 compound type
 * with "r" (real) and "i" (imaginary) fields.
 *
 * @param grp HDF5 group handle
 * @param name Name of the dataset in the group
 * @param is_complex If true, loads as complex matrix; if false, loads as real
 * matrix
 * @return MatrixVariant containing either Eigen::MatrixXd or Eigen::MatrixXcd
 * @throws std::runtime_error if dataset not found or has incorrect format
 */
MatrixVariant load_matrix_variant_from_group(H5::Group& grp,
                                             const std::string& name,
                                             bool is_complex);

// STL container operations with files

/**
 * @brief Save an STL vector to an HDF5 file as a dataset.
 * @tparam T Element type (must have corresponding h5_pred_type
 * specialization)
 * @param file HDF5 file handle
 * @param dataset_name Name for the dataset in the HDF5 file
 * @param data STL vector to save
 */
template <typename T>
void save_stl_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                      const std::vector<T>& data);

/**
 * @brief Load an STL vector from an HDF5 file dataset.
 * @tparam T Element type (must have corresponding h5_pred_type specialization)
 * @param file HDF5 file handle
 * @param dataset_name Name of the dataset in the HDF5 file
 * @return Loaded STL vector
 * @throws std::runtime_error if the dataset is not one-dimensional
 */
template <typename T>
std::vector<T> load_std_vector_from_hdf5(H5::H5File& file,
                                         const std::string& dataset_name);

// Utility functions for files

/**
 * @brief Check if a dataset exists in an HDF5 file.
 * @param file HDF5 file handle
 * @param dataset_name Name of the dataset to check
 * @return true if dataset exists, false otherwise
 */
bool dataset_exists(H5::H5File& file, const std::string& dataset_name);

/**
 * @brief Check if a group exists in an HDF5 file.
 * @param file HDF5 file handle
 * @param group_name Name of the group to check
 * @return true if group exists, false otherwise
 */
bool group_exists(H5::H5File& file, const std::string& group_name);

// Eigen matrix/vector operations with groups

/**
 * @brief Save an Eigen matrix to an HDF5 group as a dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name for the dataset in the group
 * @param matrix Eigen matrix to save
 */
void save_matrix_to_group(H5::Group& group, const std::string& dataset_name,
                          const Eigen::MatrixXd& matrix);

/**
 * @brief Save an Eigen vector to an HDF5 group as a dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name for the dataset in the group
 * @param vector Eigen vector to save
 */
void save_vector_to_group(H5::Group& group, const std::string& dataset_name,
                          const Eigen::VectorXd& vector);

/**
 * @brief Save an STL vector of size_t to an HDF5 group as a dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name for the dataset in the group
 * @param vector STL vector of size_t to save
 */
void save_vector_to_group(H5::Group& group, const std::string& dataset_name,
                          const std::vector<size_t>& vector);

/**
 * @brief Load an Eigen matrix from an HDF5 group dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Loaded Eigen matrix
 * @throws std::runtime_error if the dataset is not two-dimensional
 */
Eigen::MatrixXd load_matrix_from_group(H5::Group& group,
                                       const std::string& dataset_name);

/**
 * @brief Load an Eigen vector from an HDF5 group dataset.
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Loaded Eigen vector
 * @throws std::runtime_error if the dataset is not one-dimensional
 */
Eigen::VectorXd load_vector_from_group(H5::Group& group,
                                       const std::string& dataset_name);

/**
 * @brief Load an STL vector of size_t from an HDF5 group dataset.
 *
 * This function is useful for loading index arrays, dimensions, or other
 * unsigned integer metadata stored in HDF5 groups.
 *
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Loaded STL vector of size_t values
 * @throws std::runtime_error if the dataset is not one-dimensional
 */
std::vector<size_t> load_size_vector_from_group(
    H5::Group& group, const std::string& dataset_name);

// STL container operations with groups

/**
 * @brief Save an STL vector to an HDF5 group as a dataset.
 * @tparam T Element type (must have corresponding h5_pred_type specialization)
 * @param group HDF5 group handle
 * @param dataset_name Name for the dataset in the group
 * @param data STL vector to save
 */
template <typename T>
void save_stl_to_group(H5::Group& group, const std::string& dataset_name,
                       const std::vector<T>& data);

/**
 * @brief Load an STL vector from an HDF5 group dataset.
 * @tparam T Element type (must have corresponding h5_pred_type specialization)
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset in the group
 * @return Loaded STL vector
 * @throws std::runtime_error if the dataset is not one-dimensional
 */
template <typename T>
std::vector<T> load_std_vector_from_group(H5::Group& group,
                                          const std::string& dataset_name);

// Utility functions for groups

/**
 * @brief Check if a dataset exists in an HDF5 group.
 * @param group HDF5 group handle
 * @param dataset_name Name of the dataset to check
 * @return true if dataset exists in the group, false otherwise
 */
bool dataset_exists_in_group(H5::Group& group, const std::string& dataset_name);

/**
 * @brief Check if a subgroup exists in an HDF5 group.
 * @param group HDF5 group handle
 * @param group_name Name of the subgroup to check
 * @return true if subgroup exists, false otherwise
 */
bool group_exists_in_group(H5::Group& group, const std::string& group_name);

/**
 * @brief Save matrix variant to hdf5
 * @param is_complex Whether or not matrix variant is complex (affects how
 * stored)
 * @param matrix_variant The matrix variant to store
 * @param group Which hdf5 group to save to
 * @param storage_name How to save in the dedicated group
 */
void save_matrix_variant_to_group(
    bool is_complex, const std::shared_ptr<MatrixVariant>& matrix_variant,
    H5::Group& group, const std::string& storage_name);

/**
 * @brief Save vector variant to hdf5 group
 * @param is_vector_variant_complex Whether or not vector variant is complex
 * (affects how it is stored)
 * @param vector_variant The vector variant to store
 * @param group Which hdf5 group to save to
 * @param storage_name How to save in the dedicated group
 */
void save_vector_variant_to_group(
    bool is_vector_variant_complex,
    const std::shared_ptr<VectorVariant>& vector_variant, H5::Group& group,
    const std::string& storage_name);

/**
 * @brief Save matrix variant to group together with a sibling boolean
 * attribute recording its scalar type, suitable for round-tripping with
 * @ref load_matrix_variant_from_group.
 * @param matrix_variant The matrix variant to store
 * @param group Which hdf5 group to save to
 * @param storage_name Dataset name within the group
 * @param complex_attr_name Attribute name to record the complex/real flag
 */
void save_matrix_variant_to_group_with_complex_attr(
    const std::shared_ptr<MatrixVariant>& matrix_variant, H5::Group& group,
    const std::string& storage_name, const std::string& complex_attr_name);

/**
 * @brief Save vector variant to group together with a sibling boolean
 * attribute recording its scalar type, suitable for round-tripping with
 * @ref load_vector_variant_from_group.
 * @param vector_variant The vector variant to store
 * @param group Which hdf5 group to save to
 * @param storage_name Dataset name within the group
 * @param complex_attr_name Attribute name to record the complex/real flag
 */
void save_vector_variant_to_group_with_complex_attr(
    const std::shared_ptr<VectorVariant>& vector_variant, H5::Group& group,
    const std::string& storage_name, const std::string& complex_attr_name);
// Template implementations

// Save STL vector to HDF5 file
template <typename T>
void save_stl_to_hdf5(H5::H5File& file, const std::string& dataset_name,
                      const std::vector<T>& data) {
  auto data_type = h5_pred_type<T>::value();
  hsize_t dims[1] = {data.size()};
  H5::DataSpace dataspace(1, dims);
  H5::DataSet dataset = file.createDataSet(dataset_name, data_type, dataspace);
  if (!data.empty()) {
    dataset.write(data.data(), data_type);
  }
}

// Load STL vector from HDF5 file
template <typename T>
std::vector<T> load_std_vector_from_hdf5(H5::H5File& file,
                                         const std::string& dataset_name) {
  H5::DataSet dataset = file.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 1);
  std::vector<T> data(dims[0]);
  if (dims[0] > 0) {
    dataset.read(data.data(), h5_pred_type<T>::value());
  }
  return data;
}

// Save STL vector to HDF5 group
template <typename T>
void save_stl_to_group(H5::Group& group, const std::string& dataset_name,
                       const std::vector<T>& data) {
  auto data_type = h5_pred_type<T>::value();
  hsize_t dims[1] = {data.size()};
  H5::DataSpace dataspace(1, dims);
  H5::DataSet dataset = group.createDataSet(dataset_name, data_type, dataspace);
  if (!data.empty()) {
    dataset.write(data.data(), data_type);
  }
}

// Load STL vector from HDF5 group
template <typename T>
std::vector<T> load_std_vector_from_group(H5::Group& group,
                                          const std::string& dataset_name) {
  H5::DataSet dataset = group.openDataSet(dataset_name);
  const auto dims = hdf5::get_dataset_extents(dataset, 1);
  std::vector<T> data(dims[0]);
  if (dims[0] > 0) {
    dataset.read(data.data(), h5_pred_type<T>::value());
  }
  return data;
}

}  // namespace qdk::chemistry::data
