/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file layer.h
 * @brief Virtual node and layer definitions for the layer job graph.
 *
 * This file defines the core node types used in TRACE layer job graphs before
 * lowering to hardware-specific jobs. The primary classes are:
 * - VirtualNode: Abstract operation node with tensor metadata
 * - GlobalIOLayer: Input/output boundary nodes
 *
 * VirtualNodes represent high-level operations (e.g., matrix multiplication, convolution)
 * with symbolic tensor dimensions. During compilation, they are mapped to hardware
 * operations and lowered to Job nodes with concrete resource bindings.
 *
 * @see Job
 * @see LayerJobGraph
 */

#ifndef LAYER_H
#define LAYER_H

#include <ghl/cereal/forward_decl.h>
#include <algorithm>
#include <map>
#include <vector>
#include "../utils/forward_decl/pybind11.h"
#include "../utils/interval.h"
#include "argument.h"
#include "sym_dim.h"

/// Type alias for a single tensor's shape (vector of symbolic dimensions)
using TensorSize = std::vector<SymDim>;

/// Type alias for multiple tensor shapes (e.g., for multi-input operations)
using TensorSizes = std::vector<TensorSize>;

/// Type alias for initializer list of argument name-value pairs
using arg_init_list = std::initializer_list<std::pair<const std::string, argument>>;

/// Type alias for initializer list of tensor sizes
using tensor_size_init = std::initializer_list<TensorSize>;

/// Type alias for map of argument names to argument objects with heterogeneous lookup
using argumentMap = std::map<std::string, argument, std::less<>>;

/**
 * @class VirtualNode
 * @brief Represents an abstract operation node in the layer job graph.
 *
 * VirtualNode is the base class for all operation nodes before hardware lowering.
 * It encapsulates:
 * - Operation type (e.g., "aten::mm", "trace_ops::dense_layer")
 * - Input arguments with types and shapes
 * - Tensor size metadata with symbolic dimensions
 * - Mapping to flavors of hardware (assigned during compilation)
 * - Execution timing information (assigned during scheduling)
 *
 * VirtualNodes are created during the FX graph to GHL conversion phase and
 * are later transformed into Job nodes during the lowering phase.
 *
 * @par Lifecycle
 * 1. Created from PyTorch FX graph nodes
 * 2. Manipulated by transformations and isomorphisms
 * 3. Mapped to hardware operations
 * 4. Lowered to Job nodes with resource bindings
 *
 * @see Job
 * @see GlobalIOLayer
 * @see LayerJobGraph
 */
class VirtualNode : public ghl::BaseNode {
  std::string op_name_ = "none";           ///< Operation name (e.g., "aten::mm", "trace_ops::dense_layer")
  std::string mapping_ = "none";           ///< Hardware operation mapping (e.g., "tile_vmm", "alu_add")
  argumentMap input_arguments_ = {};       ///< Map of input argument names to argument objects
  TensorSizes tensor_sizes_ = {{}};        ///< Tensor shapes for all inputs/outputs
  std::vector<SymDim> dynamic_dims_ = {};  ///< Dynamic dimensions that vary per execution (TODO: I'm not sure these are every used)
  latency_t start_time_ = -1;              ///< Scheduled start time in cycles (-1 if unscheduled)
  latency_t end_time_ = -1;                ///< Scheduled end time in cycles (-1 if unscheduled)
  py::object output_;                      ///< Cached output from execution
  bool unlocked_ = true;                   ///< Whether this node can be modified
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Copy constructor from another VirtualNode.
   *
   * Creates a new VirtualNode by copying metadata from an existing node.
   * Used during graph transformations and cloning operations.
   *
   * @param v Shared pointer to the VirtualNode to copy from
   */
  explicit VirtualNode(std::shared_ptr<VirtualNode> v)
      : BaseNode(v->id()),
        op_name_(v->opName()),
        mapping_(v->mapping()),
        input_arguments_(v->inputArguments()),
        tensor_sizes_(v->tensorSizes()),
        dynamic_dims_(v->dynamicDims()) {};

  /**
   * @brief Constructs a VirtualNode with specified properties.
   *
   * @param id Unique identifier for this node
   * @param op_name Operation name (e.g., "aten::mm", "trace_ops::dense_layer")
   * @param mapping Hardware flavor mapping (default: "none")
   * @param input_arguments Map of input argument names to argument objects
   * @param tensor_sizes Tensor shapes for all inputs/outputs
   * @param dynamic_dims Dynamic dimensions that vary per execution
   * @param start_time Scheduled start time in cycles (default: -1 for unscheduled)
   * @param end_time Scheduled end time in cycles (default: -1 for unscheduled)
   */
  VirtualNode(int id = -1, const std::string& op_name = "", const std::string& mapping = "none", const argumentMap& input_arguments = {},
              const TensorSizes& tensor_sizes = {}, std::vector<SymDim> dynamic_dims = {}, latency_t start_time = -1,
              latency_t end_time = -1)
      : BaseNode(id),
        op_name_(op_name),
        mapping_(mapping),
        input_arguments_(input_arguments),
        tensor_sizes_(tensor_sizes),
        dynamic_dims_(dynamic_dims),
        start_time_(start_time),
        end_time_(end_time) {};

  /**
   * @brief Converts the node to a string representation.
   * @return The operation name as a string
   */
  virtual explicit operator std::string() const { return op_name_; }

  /**
   * @brief Creates a deep copy of this node.
   *
   * @return Shared pointer to the cloned VirtualNode
   */
  std::shared_ptr<BaseNode> clone() override {
    auto cloned_node =
        std::make_shared<VirtualNode>(id(), opName(), mapping(), inputArguments(), tensorSizes(), dynamicDims(), start_time_, end_time_);
    cloned_node->output(output_);
    return cloned_node;
  }

  /**
   * @brief Executes the actual underlying operation with given arguments.
   *
   * This method is called during graph execution to compute the node's output.
   *
   * @param args Positional arguments for the operation
   * @param kwargs Keyword arguments for the operation
   * @return Python object containing the operation's output
   */
  virtual py::object forward(const py::args& args, const py::kwargs& kwargs);

  /**
   * @brief Gets the operation name.
   * @return Const reference to the operation name string
   */
  const std::string& opName() const { return op_name_; }

  /**
   * @brief Sets the operation name.
   * @param op_name New operation name
   */
  void opName(std::string_view op_name) { op_name_ = op_name; }

  /**
   * @brief Gets the hardware operation mapping.
   * @return Const reference to the mapping string
   */
  virtual const std::string& mapping() const { return mapping_; }

  /**
   * @brief Sets the hardware operation mapping.
   * @param mapping New mapping name (e.g., "tile_vmm", "alu_add")
   */
  virtual void mapping(const std::string& mapping) { mapping_ = mapping; }

  /**
   * @brief Gets all input arguments.
   * @return Copy of the input arguments map
   */
  const argumentMap& inputArguments() const { return input_arguments_; }

  /**
   * @brief Gets a specific input argument by name.
   *
   * @param arg_name Name of the argument to retrieve
   * @param strict If true, throws if argument not found; otherwise returns default-constructed argument
   * @return Reference to the requested argument
   */
  argument& inputArgument(const std::string& arg_name, bool strict = true);

  /**
   * @brief Checks if an input argument exists.
   * @param arg_name Name of the argument to check
   * @return True if the argument exists
   */
  bool containsInputArgument(const std::string& arg_name) { return input_arguments_.contains(arg_name); }

  /**
   * @brief Gets all tensor sizes (const version).
   * @return Const reference to the tensor sizes vector
   *
   * @see TensorSizes
   */
  const TensorSizes& tensorSizes() const { return tensor_sizes_; }

  /**
   * @brief Gets all tensor sizes (mutable version).
   * @return Reference to the TensorSizes vector
   *
   * @see TensorSizes
   */
  TensorSizes& tensorSizes() { return tensor_sizes_; }

  /**
   * @brief Gets a specific tensor size by index.
   * @param idx Index of the TensorSize to retrieve
   * @return Reference to the TensorSize at the given index
   *
   * @see TensorSize
   */
  TensorSize& tensorSizes(int idx) { return tensor_sizes_[idx]; }

  /**
   * @brief Gets dynamic dimensions (const version).
   * @return Const reference to the dynamic dimensions vector
   */
  const std::vector<SymDim>& dynamicDims() const { return dynamic_dims_; }

  /**
   * @brief Gets dynamic dimensions (mutable version).
   * @return Reference to the dynamic dimensions vector
   */
  std::vector<SymDim>& dynamicDims() { return dynamic_dims_; }

  /**
   * @brief Sets dynamic dimensions.
   * @param dynamic_dims New dynamic dimensions vector
   */
  void dynamicDims(const std::vector<SymDim>& dynamic_dims) { dynamic_dims_ = dynamic_dims; }

  /**
   * @brief Sets all tensor sizes.
   * @param tensor_sizes New tensor sizes vector
   */
  void tensorSizes(TensorSizes tensor_sizes) { tensor_sizes_ = std::move(tensor_sizes); }

  /**
   * @brief Checks if this node is unlocked (modifiable).
   *
   * Can be used in transformations and isomorphisms.
   *
   * @return True if the node can be modified
   */
  bool unlocked() const { return unlocked_; }

  /**
   * @brief Sets the locked state of this node.
   * @param unlocked True to allow modifications, false to lock
   */
  void unlocked(bool unlocked) { unlocked_ = unlocked; }

  /**
   * @brief Converts node metadata to a Python dictionary.
   * @return Python dictionary containing node information
   */
  virtual py::dict dict();

  /**
   * @brief Sets the scheduled start time.
   * @param start_time Start time in cycles
   */
  void startTime(latency_t start_time) { start_time_ = start_time; }

  /**
   * @brief Gets the scheduled start time.
   * @return Start time in cycles (-1 if unscheduled)
   */
  latency_t startTime() const { return start_time_; }

  /**
   * @brief Sets the scheduled end time.
   * @param end_time End time in cycles
   */
  void endTime(latency_t end_time) { end_time_ = end_time; }

  /**
   * @brief Gets the scheduled end time.
   * @return End time in cycles (-1 if unscheduled)
   */
  latency_t endTime() const { return end_time_; }

  /**
   * @brief Gets the cached output from execution.
   * @return Const reference to the output Python object
   */
  const py::object& output() const { return output_; }

  /**
   * @brief Sets the cached output.
   * @param output Python object containing the execution output
   */
  void output(py::object output) { output_ = std::move(output); }

  /**
   * @brief Gets the scheduled time interval.
   * @return Interval object representing [start_time, end_time]
   */
  Interval time() const { return Interval(start_time_, end_time_); }

  /**
   * @brief Sets the scheduled time interval.
   * @param time Interval object with start and end times
   */
  void time(Interval time) {
    start_time_ = time.start();
    end_time_ = time.end();
  }

  /**
   * @brief Resets all scheduling-related state.
   *
   * This method clears:
   * - Resolved values in all symbolic dimensions (tensor sizes, dynamic dims, argument shapes)
   * - Start and end times
   *
   * Called between scheduling runs to prepare for re-scheduling with different parameters.
   */
  virtual void reset_scheduling_state() {
    // Clear resolved values in tensor sizes
    for (TensorSize& tensor_size : tensor_sizes_)
      for (SymDim& dim : tensor_size)
        dim.clear(true);

    // Clear resolved values in dynamic dimensions
    for (SymDim& dim : dynamic_dims_)
      dim.clear(true);

    // Clear resolved values in input arguments
    for (auto& [name, arg] : input_arguments_) {
      for (SymDim& dim : arg.shape())
        dim.clear(true);

      // Clear resolved values in SymDim and List[SymDim] constant values
      if (arg.type() == "SymDim") {
        auto constant_value = py::cast<SymDim>(arg.constantValue());
        constant_value.clear(true);
      } else if (arg.type() == "List[SymDim]") {
        auto constant_value = py::cast<std::vector<SymDim>>(arg.constantValue());
        for (SymDim& dim : constant_value)
          dim.clear(true);
      }
    }

    // Reset timing information
    start_time_ = -1;
    end_time_ = -1;
  }
};

/// Type alias for shared pointer to VirtualNode
using VNodePtr = std::shared_ptr<VirtualNode>;

/**
 * @class GlobalIOLayer
 * @brief Represents input/output boundary nodes in the layer job graph.
 *
 * GlobalIOLayer nodes mark the boundaries of the computation graph where data
 * enters (inputs) or exits (outputs). These nodes are special-cased during
 * transformations and are not lowered to hardware jobs.
 *
 * @par Usage
 * - Input nodes: Represent model inputs (e.g., activations, weights)
 * - Output nodes: Represent model outputs (e.g., predictions, intermediate results)
 *
 * @see VirtualNode
 */
class GlobalIOLayer : public VirtualNode {
  bool is_input_;  ///< True if this is an input node, false if output
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs a GlobalIOLayer with specified properties.
   *
   * @param id Unique identifier for this node
   * @param name Node name (used as mapping identifier)
   * @param tensor_sizes Tensor shapes for the input/output
   * @param dynamic_dims Dynamic dimensions that vary per execution
   * @param is_input True for input nodes, false for output nodes
   * @param list True if this represents a list of tensors
   * @param start_time Scheduled start time (default: -1)
   * @param end_time Scheduled end time (default: -1)
   */
  GlobalIOLayer(int id = -1, const std::string& name = "", const TensorSizes& tensor_sizes = {}, std::vector<SymDim> dynamic_dims = {},
                bool is_input = true, bool list = false, latency_t start_time = -1, latency_t end_time = -1);

  /**
   * @brief Creates a deep copy of this GlobalIOLayer.
   * @return Shared pointer to the cloned GlobalIOLayer
   */
  std::shared_ptr<BaseNode> clone() override {
    return std::make_shared<GlobalIOLayer>(id(), mapping(), tensorSizes(), dynamicDims(), isInput(),
                                           opName() == "trace_ops::passthrough_list", startTime(), endTime());
  }

  /**
   * @brief Checks if this is an input node.
   * @return True if this is an input node, false if output
   */
  bool isInput() const { return is_input_; }

  /**
   * @brief Converts node metadata to a Python dictionary.
   * @return Python dictionary containing node information
   */
  py::dict dict() override;
};

CEREAL_FWD_FORCE_DYNAMIC_INIT(layer)

#endif
