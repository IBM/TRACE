/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file execute.cpp
 * @brief Graph execution engine for LayerJobGraph with tensor propagation and validation.
 *
 * This file implements the execution logic for LayerJobGraph, enabling actual computation
 * with PyTorch tensors. The execution engine performs topological traversal of the graph,
 * executing operations in dependency order while handling:
 * - Type casting and conversion (tensors, symbolic dimensions, optional values)
 * - Dynamic dimension resolution during execution
 * - Output size validation and propagation
 * - Multi-output graph support
 * - Multi-tenant execution with subgraph isolation
 *
 * The execution follows a data-driven approach where vertices become executable once all
 * their input dependencies are satisfied. This enables efficient execution without
 * explicit scheduling.
 *
 * @par Execution Flow
 * 1. Identify root (input) and leaf (output) vertices
 * 2. Process root vertices, binding input tensors
 * 3. Maintain candidate set of vertices ready to execute
 * 4. For each candidate:
 *    - Gather inputs from predecessor outputs
 *    - Cast arguments to expected types
 *    - Execute operation via VirtualNode::forward()
 *    - Validate output sizes
 *    - Update successor candidate status
 * 5. Return output tensor(s) from leaf vertices
 *
 * @see LayerJobGraph::execute()
 * @see LayerJobGraph::execute_restricted()
 * @see VirtualNode::forward()
 */

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <unordered_map>
#include "../layers/layer.h"
#include "../layers/sym_dim.h"
#include "../utils/errors.h"
#include "../utils/regex.h"
#include "edge.h"
#include "layer_job_graph.h"

using Vertex = LayerJobGraph::VertexDescriptor;
using kwargMap = std::map<std::string, py::object, std::less<>>;

// Current limitations:
// 1. It is assumed that the network to execute has a single output (leaf) vertex.

/**
 * @brief Identifies root (input) and leaf (output) vertices in the graph.
 *
 * Traverses the graph to find vertices with no incoming edges (roots) and
 * vertices with no outgoing edges (leaves). These define the execution
 * boundaries of the graph.
 *
 * @param graph The layer job graph to analyze
 * @return Pair of (root_vertices, leaf_vertices) vectors
 *
 * @par Example
 * For a simple linear graph: Input -> Op1 -> Op2 -> Output
 * - root_vertices = [Input]
 * - leaf_vertices = [Output]
 */
std::pair<std::vector<Vertex>, std::vector<Vertex>> get_roots_and_leaves(const BaseLayerJobGraphType& graph) {
  // Discover all input (root) and output (leaf) vertices.
  std::vector<Vertex> root_vertices;
  std::vector<Vertex> leaf_vertices;
  for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
    if (boost::in_degree(v, graph) == 0) {
      root_vertices.push_back(v);
    }
    if (boost::out_degree(v, graph) == 0) {
      leaf_vertices.push_back(v);
    }
  }
  return std::make_pair(root_vertices, leaf_vertices);
}

/**
 * @brief Casts tensor arguments to operation-specific types.
 *
 * Performs specialized type conversions for tensor arguments based on their
 * semantic meaning:
 * - "indices": Converted to int64 for indexing operations
 * - "mask": Converted to bool for masking operations
 * - Other tensors: Passed through unchanged
 *
 * @param name Argument name (used to determine conversion)
 * @param generic_arg Python object containing the tensor
 * @return Type-cast tensor as Python object
 */
py::object cast_tensor(std::string_view name, const py::object& generic_arg) {
  if (name == "indices")
    return py::cast(py::cast<torch::Tensor>(generic_arg).to(torch::kInt64));
  else if (name == "mask")
    return py::cast(py::cast<torch::Tensor>(generic_arg).to(torch::kBool));
  return generic_arg;
}

/**
 * @brief Converts a symbolic dimension to its concrete integer value.
 *
 * Resolves a SymDim object to its concrete integer representation for
 * use in PyTorch operations that require actual dimension values.
 *
 * @param generic_arg Python object containing a SymDim
 * @return Concrete integer value as Python object
 */
py::object cast_sym_dim(const py::object& generic_arg) {
  return py::cast(py::cast<SymDim>(generic_arg).concreteInt());
}

/**
 * @brief Converts a list of symbolic dimensions to concrete integer values.
 *
 * Resolves each SymDim in a vector to its concrete integer representation,
 * producing a vector of integers suitable for PyTorch operations.
 *
 * @param generic_arg Python object containing a vector of SymDim
 * @return Vector of concrete integers as Python object
 */
py::object cast_sym_dim_list(const py::object& generic_arg) {
  std::vector<SymDim> sym_dims = py::cast<std::vector<SymDim>>(generic_arg);
  std::vector<int> concrete_dims;
  concrete_dims.reserve(sym_dims.size());
  for (SymDim dim : sym_dims)
    concrete_dims.emplace_back(dim.resolve());
  return py::cast(concrete_dims);
}

/**
 * @brief Handles optional tensor arguments, converting None to std::nullopt.
 *
 * Provides proper handling of optional tensor arguments by converting Python
 * None to C++ std::nullopt, while passing through actual tensors with
 * appropriate type casting.
 *
 * @param name Argument name (used for type-specific casting)
 * @param generic_arg Python object containing optional tensor or None
 * @return std::nullopt if None, otherwise type-cast tensor
 */
py::object cast_optional_tensor(std::string_view name, const py::object& generic_arg) {
  if (generic_arg.is(py::none()))
    return py::cast(std::nullopt);
  else
    return cast_tensor(name, generic_arg);
}

/**
 * @brief Dispatches argument casting based on type annotation.
 *
 * Central dispatcher for type conversion that routes to specialized casting
 * functions based on the argument's type string. Handles:
 * - SymDim: Symbolic dimensions
 * - List[SymDim]: Lists of symbolic dimensions
 * - Tensor: PyTorch tensors
 * - Optional[Tensor]: Optional tensors
 * - Other types: Passed through unchanged
 *
 * @param name Argument name (used for semantic type casting)
 * @param type Type annotation string (e.g., "Tensor", "SymDim")
 * @param generic_arg Python object to cast
 * @return Type-cast argument as Python object
 */
py::object cast_arg(std::string_view name, std::string_view type, const py::object& generic_arg) {
  if (generic_arg.ptr() == nullptr)
    return py::none();
  else if (type == "SymDim")
    return cast_sym_dim(generic_arg);
  else if (type == "List[SymDim]")
    return cast_sym_dim_list(generic_arg);
  else if (type == "Tensor")
    return cast_tensor(name, generic_arg);
  else if (type == "Optional[Tensor]")
    return cast_optional_tensor(name, generic_arg);
  return generic_arg;
}

/**
 * @brief Prepares and casts input arguments for operation execution.
 *
 * Constructs the keyword arguments dictionary for a layer's forward() call by:
 * 1. Merging constant values from the layer definition
 * 2. Casting each argument to its expected type
 * 3. Handling optional arguments (skipping if not provided)
 * 4. Special handling for negative "end" indices in slice operations
 *
 * The "end" index fix converts negative indices to positive by adding the
 * tensor dimension size, enabling Python-style negative indexing.
 *
 * @param layer VirtualNode whose inputs are being prepared
 * @param generic_kwargs Map of argument names to uncast Python objects
 * @return Python kwargs dictionary ready for forward() call
 *
 * @par Example
 * For a slice operation with end=-1:
 * - Input: start 5, end=-1, dim=0, tensor_size=[10, 20]
 * - Output: end=9 (slices from 5 to 9)
 */
py::kwargs cast_inputs(std::shared_ptr<VirtualNode> layer, kwargMap& generic_kwargs) {
  py::kwargs forward_kwargs;
  bool fix_end = false;
  for (const auto& [input_name, input] : layer->inputArguments()) {
    // Ignore arguments of "info" type; these were added for transformation reasons
    if (input.type() == "info")
      continue;
    if (!input.constantValue().is(py::none())) {
      generic_kwargs[input_name] = input.constantValue();
    }
    // If the input is optional and it is not provided, continue.
    if (input.optional() && !generic_kwargs.contains(input_name))
      continue;
    forward_kwargs[input_name.c_str()] = cast_arg(input_name, input.type(), generic_kwargs[input_name]);
    // If end is -1, this indicates that this is a slice operation from start to the end of the dimension
    // will need to be repaired to point to the last value of the dimension
    if ((input.type() == "int" || input.type() == "Optional[int]") && input_name == "end" &&
        py::cast<int64_t>(forward_kwargs[input_name.c_str()]) < 0) {
      fix_end = true;
    }
  }
  if (fix_end) {
    std::vector<SymDim> tensor_size = layer->tensorSizes()[0];
    int64_t dim = py::cast<int64_t>(forward_kwargs["dim"]);
    int64_t start_value = py::cast<int64_t>(forward_kwargs["start"]);
    int target_len = tensor_size.at(dim).concreteInt();
    forward_kwargs["end"] = target_len + start_value;
  }

  return forward_kwargs;
}

// Forward declaration for mutual recursion with handle_list_types
void check_and_update_output_sizes(const BaseLayerJobGraphType& graph, Vertex v, int size_idx, const py::object& obj);

/**
 * @brief Recursively validates output sizes for list/tuple return values.
 *
 * Helper template function that handles operations returning multiple tensors
 * as lists or tuples. Recursively validates each element in the collection.
 *
 * @tparam list_type Python list type (py::list or py::tuple)
 * @param graph The layer job graph
 * @param v Vertex whose output is being validated
 * @param size_idx Starting index in the tensor_sizes vector
 * @param obj Python list/tuple object to validate
 * @return Updated size_idx after processing all elements
 */
template <typename list_type>
int handle_list_types(const BaseLayerJobGraphType& graph, Vertex v, int size_idx, const py::object& obj) {
  auto py_list_type = py::cast<list_type>(obj);
  for (py::handle entry : py_list_type) {
    check_and_update_output_sizes(graph, v, size_idx, py::reinterpret_borrow<py::object>(entry));
    ++size_idx;
  }
  return size_idx;
}

/**
 * @brief Validates and updates output tensor sizes after operation execution.
 *
 * Performs critical validation of operation outputs by:
 * 1. Checking actual output dimensions match expected dimensions
 * 2. Resolving symbolic dimensions with concrete values
 * 3. Propagating resolved sizes to dependent operations
 * 4. Handling multi-output operations (tuples/lists)
 *
 * This function ensures type safety during execution and enables dynamic
 * dimension resolution where symbolic dimensions are replaced with actual
 * runtime values.
 *
 * @param graph The layer job graph
 * @param v Vertex whose output is being validated
 * @param size_idx Index in the vertex's tensor_sizes vector
 * @param obj Python object containing the operation output
 *
 * @throws errors::Runtime If output dimensions don't match expected sizes
 *
 * @par Size Propagation
 * When a single tensor flows to a consumer, its resolved size is propagated
 * to the consumer's input argument shape. This enables downstream operations
 * to have concrete dimension information.
 */
void check_and_update_output_sizes(const BaseLayerJobGraphType& graph, Vertex v, int size_idx, const py::object& obj) {
  auto layer = std::dynamic_pointer_cast<VirtualNode>(graph[v]);
  auto obj_type = std::string(py::str(py::type::of(obj)));  // Ugly
  // Check Tensor types for correct size
  if (obj_type == "<class 'torch.Tensor'>") {
    std::vector<int64_t> actual_size = py::cast<torch::Tensor>(obj).sizes().vec();
    std::vector<SymDim>& expected_size = layer->tensorSizes()[size_idx];
    // Check that number of dimensions match
    if (actual_size.size() != expected_size.size())
      throw errors::Runtime(
          std::format("Incorrect output size for node {}: Expected: {} Actual: {}", layer->id(), expected_size.size(), actual_size.size()));
    // Iterate over dimensions
    for (int i = 0; i < actual_size.size(); i++) {
      // If the expected dimension is not concrete, resolve it to the actual dimension value
      if (!expected_size[i].isConcrete()) {
        expected_size[i].set(actual_size[i]);
      }
      // Check that expected dimension value equals the actual dimension value
      if (actual_size[i] != expected_size[i].resolve()) {
        std::stringstream expected_string, actual_string;
        std::copy(expected_size.begin(), expected_size.end(), std::ostream_iterator<SymDim>(expected_string, " "));
        std::copy(actual_size.begin(), actual_size.end(), std::ostream_iterator<int64_t>(actual_string, " "));
        auto error = std::format("Sizes don't match for layer {} of type {}: Expected: {} Actual: {}", layer->id(), layer->mapping(),
                                 expected_string.str(), actual_string.str());
        throw errors::Runtime(error);
      }
    }
    // Update target arguments, currently only if there is only one tensor moving from source to sink and if the target is not a list of
    // tensors (e.g. tensors[0:x] for cat)
    for (auto e : boost::make_iterator_range(boost::out_edges(v, graph))) {
      auto edge = std::static_pointer_cast<Dependency>(graph[e]);
      if (!edge->hasDataDependency())
        continue;
      auto target_vertex = boost::target(e, graph);
      auto target_node = std::dynamic_pointer_cast<VirtualNode>(graph[target_vertex]);
      if (layer->tensorSizes().size() == 1 && extract_index_if_exists(edge->argumentTag()) == -1)
        target_node->inputArgument(edge->argumentTag()).shape(layer->tensorSizes()[0]);
    }
    // Resursively iterate over tuples, checking sizes of contents
  } else if (obj_type == "<class 'tuple'>") {
    size_idx = handle_list_types<py::tuple>(graph, v, size_idx, obj);
    // Resursively iterate over lists, checking sizes of contents
  } else if (obj_type == "<class 'list'>") {
    size_idx = handle_list_types<py::list>(graph, v, size_idx, obj);
  }
}

/**
 * @brief Processes root (input) vertices and initializes execution state.
 *
 * Handles the initialization phase of graph execution by:
 * 1. Binding input tensors from kwargs to root vertices
 * 2. Resolving dynamic dimensions from input shapes
 * 3. Validating input tensor sizes
 * 4. Identifying initial candidate vertices (roots with no inputs or their successors)
 *
 * Root vertices with opName "kwarg" are treated as input nodes
 * and have their outputs bound directly from kwargs. Other root vertices are
 * added to the candidate list for execution.
 *
 * @param graph The layer job graph
 * @param root_vertices Vector of root vertex descriptors
 * @param kwargs Input tensors keyed by I/O node mapping names
 * @return Tuple of (n_inputs_executed, candidate_vertices, vertex_outputs)
 *         - n_inputs_executed: Map tracking how many inputs each vertex has received
 *         - candidate_vertices: Initial set of vertices ready to execute
 *         - vertex_outputs: Map storing output tensors from executed vertices
 *
 * @throws errors::Verify If an input has more than one dynamic dimension
 */
std::tuple<std::unordered_map<Vertex, int>, std::vector<Vertex>, std::unordered_map<Vertex, py::object>> process_roots(
    const BaseLayerJobGraphType& graph, const std::vector<Vertex>& root_vertices, const py::kwargs& kwargs) {
  std::unordered_map<Vertex, int> n_inputs_executed;
  std::vector<Vertex> candidate_vertices;
  std::unordered_map<Vertex, py::object> vertex_outputs;
  for (auto root_vertex : root_vertices) {
    auto layer = std::dynamic_pointer_cast<VirtualNode>(graph[root_vertex]);
    // If the layer isn't a kwarg (e.g. aten::ones), mark it for execution
    if (layer->opName() != "kwarg") {
      candidate_vertices.push_back(root_vertex);
      continue;
    }
    assert(kwargs.contains(layer->mapping()));  // Actually the name of the input arg
    vertex_outputs[root_vertex] = kwargs[layer->mapping().c_str()];
    layer->output(kwargs[layer->mapping().c_str()]);
    if (auto dynamic_dims = layer->dynamicDims(); dynamic_dims.size() != 0) {
      if (dynamic_dims.size() > 1)
        throw errors::Verify("In what instance does an input have more than one dynamic dim?");
      dynamic_dims[0].set(py::cast<int>(vertex_outputs[root_vertex]));
    }
    check_and_update_output_sizes(graph, root_vertex, 0, vertex_outputs[root_vertex]);
    for (auto edge : boost::make_iterator_range(boost::out_edges(root_vertex, graph))) {
      auto output_vertex = boost::target(edge, graph);
      n_inputs_executed[output_vertex]++;
      if (boost::in_degree(output_vertex, graph) == n_inputs_executed[output_vertex]) {
        candidate_vertices.push_back(output_vertex);
      }
    }
  }
  return std::make_tuple(n_inputs_executed, candidate_vertices, vertex_outputs);
}

/**
 * @brief Gathers and prepares input arguments for a vertex execution.
 *
 * Collects outputs from all predecessor vertices and assembles them into
 * the input arguments for the current vertex. Handles:
 * - Regular named arguments (single tensors)
 * - Iterable arguments (lists of tensors with indexed names like "tensors[0]", "tensors[1]")
 * - Missing inputs (returns can_execute=false if any required input is unavailable)
 *
 * For iterable arguments, the function extracts indices from argument tags
 * (e.g., "tensors[2]" -> index 2) and assembles them into a Python list in
 * the correct order.
 *
 * @param graph The layer job graph
 * @param v Vertex whose inputs are being prepared
 * @param vertex_outputs Map of already-computed outputs from executed vertices
 * @return Pair of (can_execute, generic_kwargs)
 *         - can_execute: True if all required inputs are available
 *         - generic_kwargs: Map of argument names to input values
 *
 * @par Iterable Argument Handling
 * For operations like torch.cat that take a list of tensors:
 * - Input edges tagged: "tensors[0]", "tensors[1]", "tensors[2]"
 * - Output: generic_kwargs["tensors"] = [tensor0, tensor1, tensor2]
 */
std::pair<bool, kwargMap> prepare_inputs(const BaseLayerJobGraphType& graph, Vertex v,
                                         const std::unordered_map<Vertex, py::object>& vertex_outputs) {
  kwargMap generic_kwargs;
  bool can_execute = true;
  std::map<std::string, std::map<int, py::object>, std::less<>> unsorted_iterable_generic_kwargs;
  // Iterate over vertex input edges, ignoring non DataDependency edges
  for (auto edge : boost::make_iterator_range(boost::in_edges(v, graph))) {
    auto dependency = std::static_pointer_cast<Dependency>(graph[edge]);
    if (!dependency->hasDataDependency())
      continue;
    auto input_vertex = boost::source(edge, graph);
    if (!vertex_outputs.contains(input_vertex) || vertex_outputs.at(input_vertex).is(py::none())) {
      can_execute = false;
      break;
    }
    auto input = vertex_outputs.at(input_vertex);
    auto input_name = dependency->argumentTag();
    // Handle iterable inputs
    if (int input_index = extract_index_if_exists(input_name); input_index >= 0) {
      std::string base_input_name = extract_base_name(input_name);
      if (!unsorted_iterable_generic_kwargs.contains(base_input_name))
        unsorted_iterable_generic_kwargs[base_input_name] = std::map<int, py::object>();
      unsorted_iterable_generic_kwargs[base_input_name][input_index] = input;
    } else {
      generic_kwargs[input_name] = input;
    }
  }
  for (const auto& [key, value] : unsorted_iterable_generic_kwargs) {
    py::list iterable_inputs;
    // Iterate once over value, inserting py::none()
    for (auto _ : value)
      iterable_inputs.append(py::none());
    // Iterate again over value, inserting the actual values. Value may be out of order(?)
    for (const auto& [inner_key, inner_value] : value) {
      if (inner_key == py::len(iterable_inputs)) {  // TODO: Handle this properly.
        iterable_inputs.append(inner_value);
      } else {
        iterable_inputs[inner_key] = inner_value;
      }
    }
    generic_kwargs[key] = iterable_inputs;
  }
  return std::make_pair(can_execute, generic_kwargs);
}

/**
 * @brief Updates the candidate vertex set after executing a vertex.
 *
 * After a vertex completes execution, this function:
 * 1. Increments the input counter for each successor vertex
 * 2. Adds successors to the candidate set if all their inputs are now available
 *
 * @param graph The layer job graph
 * @param v Vertex that just completed execution
 * @param n_inputs_executed Map tracking input counts (updated in-place)
 * @param new_candidate_vertices Vector of new candidates (updated in-place)
 */
void update_candidate_vertices(const BaseLayerJobGraphType& graph, Vertex v, std::unordered_map<Vertex, int>& n_inputs_executed,
                               std::vector<Vertex>& new_candidate_vertices) {
  for (auto edge : boost::make_iterator_range(boost::out_edges(v, graph))) {
    auto output_vertex = boost::target(edge, graph);
    n_inputs_executed[output_vertex]++;
    if (boost::in_degree(output_vertex, graph) == n_inputs_executed[output_vertex])
      new_candidate_vertices.push_back(output_vertex);
  }
}

/**
 * @brief Core execution engine implementing topological graph traversal.
 *
 * Executes all operations in the graph in dependency order using a data-driven
 * approach. The algorithm maintains a set of candidate vertices (those with all
 * inputs satisfied) and executes them iteratively until all vertices complete.
 *
 * @par Execution Algorithm
 * 1. Reset all vertex scheduling state
 * 2. Process root vertices, binding inputs
 * 3. While candidates exist:
 *    a. For each candidate vertex:
 *       - Gather inputs from predecessors
 *       - If inputs incomplete, defer to next iteration
 *       - Cast arguments to expected types
 *       - Execute operation via forward()
 *       - Validate output sizes
 *       - Update successor candidate status
 *    b. Replace candidate set with newly-ready vertices
 * 4. Return output(s) from leaf vertices
 *
 * @param graph The layer job graph to execute
 * @param root_vertices Input vertices
 * @param leaf_vertices Output vertices
 * @param kwargs Input tensors keyed by I/O node names
 * @return Single output tensor (if one leaf) or list of tensors (if multiple leaves)
 *
 * @note For multi-tenant systems, returns a list of all outputs
 *
 * @par Debugging Support
 * Commented code exists to save all vertex outputs to "vertex_outputs.pth"
 * for debugging purposes.
 */
py::object execute_impl(const BaseLayerJobGraphType& graph, std::vector<Vertex> const& root_vertices,
                        std::vector<Vertex> const& leaf_vertices, const py::kwargs& kwargs) {
  spdlog::debug("Executing layer job graph ...");
  std::unordered_map<Vertex, int> n_inputs_executed;      // Number of executed parents for each vertex
  std::vector<Vertex> candidate_vertices;                 // Vector of vertices who can possibly be executed
  std::unordered_map<Vertex, py::object> vertex_outputs;  // Map to store the outputs from each vertex.
  for (Vertex vertex_id : b::make_iterator_range(boost::vertices(graph)))
    std::dynamic_pointer_cast<VirtualNode>(graph[vertex_id])->reset_scheduling_state();
  // Process roots
  std::tie(n_inputs_executed, candidate_vertices, vertex_outputs) = process_roots(graph, root_vertices, kwargs);
  // Iterate over candidate_vertices until there are none left
  while (!candidate_vertices.empty()) {
    std::vector<Vertex> new_candidate_vertices;
    for (auto v : candidate_vertices) {
      // Attempt to gather all inputs
      auto [can_execute, generic_kwargs] = prepare_inputs(graph, v, vertex_outputs);
      // If not all inputs are ready, push the vertex back to new_candidate_vertices
      if (!can_execute) {
        new_candidate_vertices.push_back(v);
        continue;
      }
      Vertex vv = v;
      auto layer = std::dynamic_pointer_cast<VirtualNode>(graph[v]);
      spdlog::trace("Executing vertex {} (cls id {}) op_name: {}", v, layer->id(), layer->opName());
      // Cast inputs accordingly and call the underlying kernel.
      py::kwargs forward_kwargs = cast_inputs(layer, generic_kwargs);

      py::args args;
      if (std::dynamic_pointer_cast<GlobalIOLayer>(layer)) {
        vertex_outputs[v] = forward_kwargs["self"];
      } else {
        vertex_outputs[v] = layer->forward(args, forward_kwargs);
      }
      layer->output(vertex_outputs[v]);
      check_and_update_output_sizes(graph, v, 0, vertex_outputs[v]);

      // Then, determine all new candiate vertices (new_candidate_vertices updated in place)
      update_candidate_vertices(graph, v, n_inputs_executed, new_candidate_vertices);
    }
    candidate_vertices = new_candidate_vertices;
  }

  py::dict d;
  for (auto const& [key, val] : vertex_outputs) {
    d[pybind11::cast(key)] = val;
  }
  // py::object t = py::module_::import("torch");
  // t.attr("save")(d, "vertex_outputs.pth");

  if (leaf_vertices.size() == 1)
    return vertex_outputs[leaf_vertices[0]];
  else {
    py::list lst;
    for (auto leaf : leaf_vertices)
      lst.append(vertex_outputs[leaf]);
    return lst;
  }
}

py::object LayerJobGraph::execute(const py::kwargs& kwargs) {
  // Find all roots and leaves
  auto [root_vertices, leaf_vertices] = get_roots_and_leaves(graph_);
  return execute_impl(graph_, root_vertices, leaf_vertices, kwargs);
}

py::object LayerJobGraph::execute_restricted(std::unordered_set<std::string> const& model_prefix, const py::kwargs& kwargs) {
  std::vector<Vertex> root_vertices;
  std::vector<Vertex> leaf_vertices;
  for (auto v : boost::make_iterator_range(boost::vertices(graph_))) {
    std::string name = std::dynamic_pointer_cast<VirtualNode>(graph_[v])->mapping();
    auto pos = name.find('#');
    std::string prefix = "";
    if (pos != std::string::npos)
      prefix = name.substr(0, pos);

    if (model_prefix.contains(prefix) && boost::in_degree(v, graph_) == 0) {
      root_vertices.push_back(v);
    }
    if (model_prefix.contains(prefix) && boost::out_degree(v, graph_) == 0) {
      leaf_vertices.push_back(v);
    }
  }
  return execute_impl(graph_, root_vertices, leaf_vertices, kwargs);
}
