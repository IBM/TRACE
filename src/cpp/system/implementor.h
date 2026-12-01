/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file implementor.h
 * @brief Hardware operation implementor definitions.
 *
 * This file defines the Implementor class which represents a concrete hardware
 * unit that can execute specific operations. Implementors are defined in the
 * system YAML file under the "ops:" section and specify the hardware characteristics
 * for operation execution including width, latency, and energy parameters.
 *
 * Each Implementor maps to a specific implementation type (e.g., "add", "matmul")
 * and can have associated transformations that modify the operation before execution.
 *
 * @note This file includes pybind11 and should be kept out of other headers where
 *       possible to minimize compilation dependencies.
 *
 * @par TODO: Choose a better name than implementor, that aligns better to the naming convention in system.yaml.
 * Double check this documentation against the interaction between this class and the yaml.
 * @see System
 * @see ResourceNode
 */

#ifndef OP_MANAGER_H
#define OP_MANAGER_H

// Try to keep this file out of other h files where possible, as it pulls in the pybind11 library.
#include <ghl/cereal/forward_decl.h>
#include <pybind11/pybind11.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;

/**
 * @class Implementor
 * @brief Represents a hardware unit that implements specific operations.
 *
 * An Implementor corresponds to an entry in the system YAML file under "ops:".
 * It defines a concrete hardware unit with specific characteristics such as:
 * - Operation type it implements (e.g., "add", "matmul", "conv2d")
 * - Bit width for data processing
 * - Tags for categorization and selection
 * - Transformations to apply before execution
 *
 * Implementors are used during compilation to map high-level operations to
 * specific hardware units, enabling accurate performance and energy modeling.
 *
 * @par YAML Example
 * @code{.yaml}
 * ops:
 *   alu_add:
 *     type: add
 *     width: 32
 *     tags: [digital, arithmetic]
 *     base_latency: 1
 *     pipeline_stages: 1
 * @endcode
 *
 * @see System
 * @see ResourceNode
 */
class Implementor {
  std::string name_ = "";
  std::string implements_ = "";
  std::unordered_set<std::string> tags_;
  int width_ = INT_MIN;
  std::vector<std::pair<std::string, py::kwargs>> transformations_;
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs an Implementor with specified properties.
   *
   * @param name Unique identifier for this implementor (e.g., "alu_add")
   * @param implements Operation type this implementor executes (e.g., "add", "matmul")
   * @param tags Set of tags for categorization (e.g., "digital", "analog", "arithmetic")
   * @param width Bit width for data processing (default: INT_MIN for unspecified)
   * @param transformations List of transformation functions to apply with their arguments
   */
  Implementor(const std::string& name = "", const std::string& implements = "",
              const std::unordered_set<std::string>& tags = std::unordered_set<std::string>(), int width = INT_MIN,
              const std::vector<std::pair<std::string, py::kwargs>>& transformations = {})
      : name_(name), implements_(implements), tags_(tags), width_(width), transformations_(transformations) {}

  /**
   * @brief Gets the unique name of this implementor.
   *
   * @return The implementor's identifier as specified in the YAML file
   */
  const std::string& name() const { return name_; }

  /**
   * @brief Gets the operation type this implementor executes.
   *
   * @return The implementation type string (e.g., "add", "matmul", "conv2d")
   */
  const std::string& implements() const { return implements_; }

  /**
   * @brief Gets the tags associated with this implementor.
   *
   * Tags are used for categorization and selection during compilation.
   *
   * @return Set of tag strings
   */
  const std::unordered_set<std::string>& tags() const { return tags_; }

  /**
   * @brief Gets the bit width for data processing.
   *
   * @return Bit width (e.g., 8, 16, 32), or INT_MIN if unspecified
   */
  int width() const { return width_; }

  /**
   * @brief Gets the list of transformations to apply.
   *
   * Transformations are Python functions with keyword arguments that modify
   * the operation before execution on this hardware unit.
   *
   * @return Vector of (transformation_name, kwargs) pairs
   */
  const std::vector<std::pair<std::string, py::kwargs>>& transformations() const { return transformations_; }
};

/// Map type for storing implementors by name with efficient lookup
using OpMap = std::map<std::string, std::shared_ptr<Implementor>, std::less<>>;

#endif