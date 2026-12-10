/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file argument.h
 * @brief Operation argument representation for layer nodes.
 *
 * This file defines the argument class which represents input arguments to
 * operations in the layer job graph. Arguments can be tensors, scalars, or
 * other types, and may have constant values or symbolic shapes.
 *
 * Arguments support both required and optional parameters, with type information
 * and shape specifications for tensor arguments.
 *
 * @see VirtualNode
 * @see SymDim
 */

#ifndef LAYERS_ARGUMENT_H
#define LAYERS_ARGUMENT_H
#include <ghl/cereal/forward_decl.h>
#include <memory>
#include <string>
#include "../utils/forward_decl/pybind11.h"
namespace py = pybind11;

class SymDim;

/**
 * @class argument
 * @brief Represents an input argument to an operation in the layer job graph.
 *
 * The argument class encapsulates metadata about operation inputs including:
 * - Type information (e.g., "Tensor", "int", "float", "SymDim")
 * - Optional/required status
 * - Constant values for compile-time known arguments
 * - Shape information for tensor arguments (using SymDim for dynamic shapes)
 *
 * Arguments are used to track data flow and dependencies between operations
 * during compilation and transformation.
 *
 * @par Argument Types
 * Common types include:
 * - "Tensor": Multi-dimensional array
 * - "int", "float", "bool": Scalar values
 * - "SymDim": Symbolic dimension value
 * - "List[SymDim]": List of symbolic dimensions
 *
 * @par Example Usage
 * @code
 * // Tensor argument with shape
 * argument tensor_arg("Tensor", false);
 * tensor_arg.shape({SymDim(128), SymDim("seq_len")});
 *
 * // Constant scalar argument
 * argument scalar_arg("int", false, py::cast(42));
 * @endcode
 *
 * @see VirtualNode::inputArguments()
 * @see SymDim
 */
class argument {
  std::string type_;
  bool optional_;
  std::shared_ptr<py::object> constant_value_;
  std::vector<SymDim> shape_;
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs an argument with type and optional status.
   * @param type Type string (e.g., "Tensor", "int", "float")
   * @param optional True if argument is optional, false if required
   */
  argument(const std::string& type = "", bool optional = false);

  /**
   * @brief Constructs an argument with type, optional status, stored constant value, and shape.
   *
   * @param type Type string.
   * @param optional True if argument is optional.
   * @param constant_value Python object containing the constant value.
   * @param shape Shape specification stored with this argument (default: empty).
   */
  argument(const std::string& type, bool optional, const py::object& constant_value, std::vector<SymDim> shape = std::vector<SymDim>());

  /**
   * @brief Gets the argument type string.
   * @return Type string (e.g., "Tensor", "int", "SymDim")
   */
  const std::string& type() const { return type_; }

  /**
   * @brief Checks if this argument is optional.
   * @return True if optional, false if required
   */
  bool optional() const { return optional_; }

  /**
   * @brief Gets the stored constant value.
   *
   * @return Python object containing the stored constant value; defaults to
   * py::none() for arguments constructed without one.
   */
  py::object constantValue() const;

  /**
   * @brief Sets the constant value for this argument.
   *
   * The provided object is deep-copied before storage.
   *
   * @param constant_value Python object to deep-copy and store as the constant value.
   */
  void constantValue(const py::object& constant_value);

  /**
   * @brief Gets mutable reference to the shape vector.
   * @return Reference to shape specification
   */
  std::vector<SymDim>& shape() { return shape_; }

  /**
   * @brief Gets const reference to the shape vector.
   * @return Const reference to shape specification
   */
  const std::vector<SymDim>& shape() const { return shape_; }

  /**
   * @brief Sets the shape for this argument.
   * @param shape Shape specification as vector of SymDim
   */
  void shape(std::vector<SymDim> shape) { shape_ = std::move(shape); }

  /**
   * @brief Converts this argument to a Python dictionary representation.
   *
   * The current implementation serializes the argument type, optional flag,
   * and a stringified constant value when one is present.
   *
   * @return Python dict containing the serialized argument properties.
   */
  py::dict dict();
};

CEREAL_FWD_FORCE_DYNAMIC_INIT(argument)

#endif