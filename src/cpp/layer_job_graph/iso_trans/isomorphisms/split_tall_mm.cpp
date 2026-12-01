/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_tall_mm.cpp
 * @brief Isomorphism for splitting tall matrix multiplication operations.
 *
 * This file implements an isomorphism that splits matrix multiplication
 * operations that exceed a maximum height constraint into multiple smaller
 * operations with accumulation. This is commonly used to fit large matrix
 * operations onto hardware with limited tile sizes.
 *
 * The transformation splits the weight matrix along its height dimension,
 * creates separate MM operations for each slice, and inserts accumulation
 * jobs to combine the results.
 *
 * @see common/mm.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <magic_enum/magic_enum.hpp>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../system/implementor.h"
#include "../../../system/system.h"
#include "../../edge.h"
#include "common/edge_comp_functions.h"
#include "common/mm.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class SplitTallMMIsomorphism
 * @brief Isomorphism for splitting tall matrix multiplication operations.
 *
 * This isomorphism detects matrix multiplication operations where the weight
 * matrix height exceeds a specified maximum, and splits them into multiple
 * smaller operations. The results are then accumulated using addition operations.
 *
 * The transformation supports both dense_layer and standard MM operations,
 * and can use either sequential accumulation or tree-based accumulation.
 *
 * @par Transformation Process
 * 1. Identify MM operation with oversized height dimension
 * 2. Calculate number of splits needed based on max_height
 * 3. Create slice operations for input and weight tensors
 * 4. Create new MM operations for each slice
 * 5. Insert accumulation jobs to combine partial results
 *
 * @par Example
 * Input: MM with weight shape [1024, 512] and max_height=512
 * Output: 2 MM operations with shapes [512, 512] each, plus accumulation
 *
 * @note The author has flagged a potential bug in split_mm_layer regarding
 *       is_dense and tensor_size of weight slices (line 32).
 */
class SplitTallMMIsomorphism : public IsomorphismType {
  /** @brief Maximum allowed height for matrix multiplication operations. */
  int max_height_;

  /** @brief Accumulation style: true for sequential, false for tree-based. */
  bool accumulation_style_ = true;

  /** @brief Implementor for accumulation operations (add jobs). */
  std::shared_ptr<Implementor> add_impl_;

 public:
  /**
   * @brief Constructs a SplitTallMMIsomorphism instance.
   *
   * @param input_graph The pattern graph to match against (typically from mm_graph()).
   * @param max_height Maximum allowed height for MM operations.
   * @param add_impl Implementor for accumulation operations.
   */
  SplitTallMMIsomorphism(const BaseLayerJobGraphType& input_graph, int max_height, std::shared_ptr<Implementor> add_impl)
      : IsomorphismType(input_graph), max_height_(max_height), add_impl_(add_impl) {};

  /**
   * @brief Returns vertex comparison function for isomorphism matching.
   * @return Function that matches unlocked VirtualNode vertices.
   */
  VertexCompFunction vertex_comp_function() { return is_base_layer(); }

  /**
   * @brief Validates whether a discovered isomorphism should be transformed.
   *
   * Checks if the matched MM operation exceeds the maximum height constraint.
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The discovered isomorphism mapping.
   * @return true if the MM operation is oversized and should be split.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    auto applied_graph = apply_isomorphism_to_graph(graph, isomorphism);
    return check_if_oversize(applied_graph, max_height_, tw::TALL);
  }

  /**
   * @brief Splits a matrix multiplication layer into multiple smaller operations.
   *
   * Creates slice operations for both input and weight tensors, and generates
   * new MM operations for each slice. The slicing is performed along the height
   * dimension of the weight matrix.
   *
   * @param mm_layer The original MM job to split.
   * @param is_dense true if operation is dense_layer, false for standard MM.
   * @param input_width Width of the input tensor.
   * @param output_width Width of the output tensor.
   * @param n_splits Vector specifying the height of each split.
   * @return Vector of layer groups, each containing [input_slice, weight_slice, mm_op].
   *
   * @warning [POTENTIAL BUG] The author notes there may be a bug dealing with
   *          is_dense and the tensor_size of the weight slice (line 32 comment).
   *          The weight_shape calculation may not correctly handle all cases.
   */
  std::vector<std::vector<std::shared_ptr<VirtualNode>>> split_mm_layer(std::shared_ptr<Job> mm_layer, bool is_dense, int input_width,
                                                                        int output_width, std::vector<int> n_splits) {
    std::vector<std::vector<std::shared_ptr<VirtualNode>>> layers;
    int height_dim = is_dense ? 1 : 0;
    int current_offset = 0;
    for (int offset : n_splits) {
      auto input_slice_node = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                            arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                           {"dim", {"int", false, py::int_(1)}},
                                                                           {"start", {"int", false, py::int_(current_offset)}},
                                                                           {"end", {"int", false, py::int_(current_offset + offset)}}}),
                                                            tensor_size_init({{input_width, offset}}));  // input
      TensorSizes weight_shape = is_dense ? TensorSizes({{output_width, offset}}) : TensorSizes({{offset, output_width}});
      auto weight_slice_node = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                             arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                            {"dim", {"int", false, py::int_(height_dim)}},
                                                                            {"start", {"int", false, py::int_(current_offset)}},
                                                                            {"end", {"int", false, py::int_(current_offset + offset)}}}),
                                                             weight_shape);  // weight
      std::shared_ptr<Job> new_mm_node = std::dynamic_pointer_cast<Job>(mm_layer->clone());
      current_offset += offset;
      layers.push_back(std::vector<std::shared_ptr<VirtualNode>>({input_slice_node, weight_slice_node, new_mm_node}));
    }
    return layers;
  }

  /**
   * @brief Inserts accumulation jobs to combine partial MM results.
   *
   * Creates addition operations to accumulate the results from multiple split
   * MM operations. Supports two accumulation styles:
   * - Sequential (accumulation_style=true): Accumulates results one by one in order
   * - Tree-based (accumulation_style=false): Accumulates results in a binary tree pattern
   *
   * @param ret_graph The graph to insert accumulation jobs into (modified in place).
   * @param vertices_to_accum Vector of vertices whose outputs should be accumulated.
   * @param add_impl Implementor for the addition operations.
   * @param accumulation_style true for sequential, false for tree-based accumulation.
   *
   * @post New addition vertices are added to ret_graph.
   * @post Edges are created connecting the vertices_to_accum to the addition operations.
   *
   * @par Sequential Accumulation
   * For inputs [A, B, C, D]: ((A + B) + C) + D
   *
   * @par Tree-Based Accumulation
   * For inputs [A, B, C, D]: (A + B) + (C + D)
   * Handles odd-sized inputs by carrying forward the last element.
   *
   * @warning [POTENTIAL BUG] Line 95-96: When vertices_to_accum.size() is odd,
   *          the last vertex is carried forward without checking if it's still
   *          valid after the loop iteration. This could cause issues if the
   *          vector is modified elsewhere.
   */
  void insert_accumulation_jobs(BaseLayerJobGraphType& ret_graph, std::vector<VertexDescriptor> vertices_to_accum,
                                std::shared_ptr<Implementor> add_impl, bool accumulation_style) {
    TensorSizes accum_shape = std::dynamic_pointer_cast<VirtualNode>(ret_graph[vertices_to_accum[0]])->tensorSizes();
    argumentMap accum_arguments{
        {"self", {"Tensor", false, py::none()}}, {"other", {"Tensor", false, py::none()}}, {"alpha", {"number", true, py::none()}}};
    VertexDescriptor previous_vertex;
    std::shared_ptr<VirtualNode> base_accum_node;
    if (add_impl->name() != "") {
      // TODO: revisit the width field
      base_accum_node = std::make_shared<Job>(-1, "aten::add.Tensor", add_impl->name(), add_impl->width(), accum_arguments, accum_shape);
    } else {
      base_accum_node = std::make_shared<VirtualNode>(-1, "aten::add.Tensor", "none", accum_arguments, accum_shape);
    }
    if (accumulation_style) {
      for (auto vertex_to_accum : vertices_to_accum) {
        if (vertex_to_accum == vertices_to_accum[0]) {
          previous_vertex = vertex_to_accum;
          continue;
        }
        assert(base_accum_node->tensorSizes() == std::dynamic_pointer_cast<VirtualNode>(ret_graph[vertex_to_accum])->tensorSizes());
        VertexDescriptor new_accum_vertex = b::add_vertex(std::dynamic_pointer_cast<VirtualNode>(base_accum_node->clone()), ret_graph);
        b::add_edge(vertex_to_accum, new_accum_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
        b::add_edge(previous_vertex, new_accum_vertex, std::make_shared<Dependency>(-1, "other"), ret_graph);
        previous_vertex = new_accum_vertex;
      }
    } else {
      while (vertices_to_accum.size() != 1) {
        std::vector<VertexDescriptor> new_vertices;
        for (size_t v0 = 0, v1 = 1; v1 < vertices_to_accum.size(); v0 += 2, v1 += 2) {
          assert(base_accum_node->tensorSizes() == std::dynamic_pointer_cast<VirtualNode>(ret_graph[vertices_to_accum[v0]])->tensorSizes());
          assert(base_accum_node->tensorSizes() == std::dynamic_pointer_cast<VirtualNode>(ret_graph[vertices_to_accum[v1]])->tensorSizes());
          VertexDescriptor new_accum_vertex = b::add_vertex(std::dynamic_pointer_cast<VirtualNode>(base_accum_node->clone()), ret_graph);
          b::add_edge(vertices_to_accum[v0], new_accum_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
          b::add_edge(vertices_to_accum[v1], new_accum_vertex, std::make_shared<Dependency>(-1, "other"), ret_graph);
          new_vertices.push_back(new_accum_vertex);
        }
        if (vertices_to_accum.size() > 1 && vertices_to_accum.size() % 2 == 1)
          new_vertices.push_back(vertices_to_accum.back());
        vertices_to_accum = new_vertices;
      }
    }
  }

  /**
   * @brief Constructs the transformed graph with split MM operations.
   *
   * This is the main transformation method that:
   * 1. Identifies the MM operation and its input/weight vertices
   * 2. Calculates how to split the operation based on max_height
   * 3. Creates slice operations for input and weight tensors
   * 4. Creates new MM operations for each slice
   * 5. Inserts accumulation jobs to combine results
   * 6. Updates the isomorphism mapping to reflect the new graph structure
   *
   * @param input_graph The subgraph extracted from the original graph.
   * @param isomorphism The isomorphism mapping (modified to reflect new structure).
   * @return The transformed graph with split operations and accumulation.
   *
   * @post The original MM vertex is removed from the graph.
   * @post New slice, MM, and accumulation vertices are added.
   * @post The isomorphism mapping is updated to map pattern vertices to new vertices.
   *
   * @par Split Calculation
   * The method divides the height dimension as evenly as possible, with
   * remainder elements distributed to the first splits (e.g., height=10,
   * max_height=3 produces splits of [4, 3, 3]).
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType ret_graph = input_graph;
    auto [mm_vertex, input_vertex, weight_vertex, bias_vertex, bias_io_vertex, activation_vertex] = identify_mm_vertices(ret_graph, true);
    auto mm_node = std::dynamic_pointer_cast<Job>(ret_graph[mm_vertex]);
    auto input_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[input_vertex]);
    auto weight_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[weight_vertex]);

    bool is_dense = (mm_node->opName() == "trace_ops::dense_layer");
    int width_dim = is_dense ? 0 : 1;
    int height_dim = is_dense ? 1 : 0;
    int inp_width = static_cast<int>(input_node->tensorSizes(0)[0]);
    int inp_height = static_cast<int>(weight_node->tensorSizes(0)[height_dim]);
    int out_width = static_cast<int>(weight_node->tensorSizes(0)[width_dim]);
    std::vector<int> n_splits((int)ceil((double)(inp_height) / (double)max_height_), 0);  // Number of tiles required for tall layer
    int split = 0;
    int base_split_len = inp_height / n_splits.size();  // Divide weights evenly among tiles
    for (; split < inp_height % n_splits.size(); split++)
      n_splits[split] = base_split_len + 1;
    for (; split < n_splits.size(); split++)
      n_splits[split] = base_split_len;

    std::vector<std::vector<std::shared_ptr<VirtualNode>>> layers = split_mm_layer(mm_node, is_dense, inp_width, out_width, n_splits);
    b::clear_vertex(mm_vertex, ret_graph);
    b::remove_vertex(mm_vertex, ret_graph);
    std::vector<VertexDescriptor> vertices_to_accum;
    for (const auto& layer_group : layers) {
      VertexDescriptor split_input_vertex = b::add_vertex(layer_group.at(0), ret_graph);
      VertexDescriptor split_weight_vertex = b::add_vertex(layer_group.at(1), ret_graph);
      VertexDescriptor new_mm_vertex = b::add_vertex(layer_group.at(2), ret_graph);
      b::add_edge(input_vertex, split_input_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
      b::add_edge(weight_vertex, split_weight_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
      b::add_edge(split_input_vertex, new_mm_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
      b::add_edge(split_weight_vertex, new_mm_vertex, std::make_shared<Dependency>(-1, "mat2"), ret_graph);
      vertices_to_accum.push_back(new_mm_vertex);
    }
    // Insert accumulation jobs. ret_graph is updated in-place
    insert_accumulation_jobs(ret_graph, vertices_to_accum, add_impl_, accumulation_style_);
    // Update the isomorphism, matching the new add vertex with the old last matched vertex
    auto old_iso = isomorphism;
    isomorphism.clear();
    isomorphism[0] = old_iso[0];
    isomorphism[1] = old_iso[1];
    isomorphism[b::num_vertices(ret_graph) - 1] = old_iso[2];
    return ret_graph;
  }

  /**
   * @brief Defines edge reconnection logic after splitting wide.
   *
   * Reconnects edges to route data through the new affine operation:
   * - Incoming edges: Connect to the original job (input_vertex)
   * - Outgoing edges: Connect from the last job (last accumulation)
   *
   * @return Edge reconstruction function that reconnects the split tall mms.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [*this](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
                   const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>& roots,
                   const std::vector<VertexDescriptor>&, BaseLayerJobGraphType& graph) {
      for (auto& [src, _old_trg, new_trg, i_edge_properties] : external_incoming_edges)
        boost::add_edge(src, new_trg, i_edge_properties, graph);
      for (auto& [trg, _old_src, _new_src, o_edge_properties] : external_outgoing_edges)
        boost::add_edge(_new_src, trg, o_edge_properties, graph);
    };
  }
};

namespace split_tall_mm_register {
/**
 * @brief Factory function to create a SplitTallMMIsomorphism instance.
 *
 * Creates an isomorphism with the standard MM pattern graph and the specified
 * height constraint and accumulation implementor.
 *
 * @param max_height Maximum allowed height for MM operations.
 * @param add_impl Implementor for accumulation operations.
 * @return Shared pointer to the created isomorphism.
 */
std::shared_ptr<SplitTallMMIsomorphism> split_tall_mm_isomorphism(int max_height, std::shared_ptr<Implementor> add_impl) {
  BaseLayerJobGraphType input_graph = mm_graph();
  return std::make_shared<SplitTallMMIsomorphism>(input_graph, max_height, add_impl);
}

/**
 * @brief Factory function for creating split_tall_mm isomorphism from Python kwargs.
 *
 * Extracts parameters from Python keyword arguments and creates a
 * SplitTallMMIsomorphism instance. Validates that the requested add operation
 * implementor exists in the system and can implement aten::add.
 *
 * @param kwargs Python keyword arguments containing:
 *               - "max_height" (int, required): Maximum height constraint
 *               - "add_op_name" (string, optional): Name of add implementor
 *               - "system" (System, required if add_op_name provided): Hardware system
 * @return Shared pointer to the created isomorphism.
 *
 * @throws errors::Runtime If add_op_name is not found in the system.
 * @throws errors::Verify If the specified op cannot implement aten::add.
 *
 * @par Example Usage (from Python)
 * @code
 * apply_isomorphism(graph, "split_tall_mm",
 *                   max_height=512,
 *                   add_op_name="alu_add",
 *                   system=system)
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  auto add_impl = std::make_shared<Implementor>();
  if (kwargs.contains("add_op_name")) {
    if (!kwargs.contains("system"))
      throw errors::Runtime("system required if add_op_name set");
    auto system = kwargs["system"].cast<const System&>();
    // Check that implementor requested can implement the add
    auto add_job_name = kwargs["add_op_name"].cast<std::string>();
    if (!system.ops().contains(add_job_name))
      throw errors::Runtime(std::format("Could not find op {} in system", add_job_name));
    std::shared_ptr<Implementor> op = system.ops().at(add_job_name);
    const ImplementationMap& system_implementations = system.implementations();
    const std::vector<std::string>& possible_ops = system_implementations.at(op->implements());
    if (std::ranges::find(possible_ops, "aten::add") == possible_ops.end())
      throw errors::Verify(std::format("Could not find kernel aten::add in op {}", add_job_name));
    add_impl = op;
  }
  return split_tall_mm_isomorphism(kwargs["max_height"].cast<int>(), add_impl);
};

/**
 * @brief Registers the split_tall_mm isomorphism in the global registry.
 *
 * This macro invocation registers the isomorphism under the name "split_tall_mm",
 * making it available for use via apply_isomorphism() and in transformation
 * pipeline YAML files.
 *
 * @see REGISTER_ISOMORPHISM
 * @see register_isomorphism.h
 */
REGISTER_ISOMORPHISM("split_tall_mm")
}  // namespace split_tall_mm_register