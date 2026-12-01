/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_wide_mm.cpp
 * @brief Isomorphism for splitting wide matrix multiplication operations.
 *
 * This file implements an isomorphism that splits matrix multiplication
 * operations that exceed a maximum width constraint into multiple smaller
 * operations with concatenation. This is commonly used to fit large matrix
 * operations onto hardware with limited tile sizes.
 *
 * The transformation splits the weight matrix along its width dimension,
 * creates separate MM operations for each slice, and concatenates the results.
 * Unlike split_tall_mm which uses accumulation, this transformation preserves
 * the full output by concatenating partial results.
 *
 * @see common/mm.h
 * @see split_tall_mm.cpp
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../edge.h"
#include "common/edge_comp_functions.h"
#include "common/mm.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class SplitWideMMIsomorphism
 * @brief Isomorphism for splitting wide matrix multiplication operations.
 *
 * This isomorphism detects matrix multiplication operations where the weight
 * matrix width exceeds a specified maximum, and splits them into multiple
 * smaller operations. The results are then concatenated along the width dimension.
 *
 * The transformation supports both dense_layer and standard MM operations,
 * and can optionally split bias and activation operations when split_bias_act is true.
 *
 * @par Transformation Process
 * 1. Identify MM operation with oversized width dimension
 * 2. Calculate number of splits needed based on max_width
 * 3. Create slice operations for weight tensors (and optionally bias)
 * 4. Create new MM operations for each slice (and optionally bias/activation)
 * 5. Insert concatenation operation to combine partial results
 *
 * @par Example
 * Input: MM with weight shape [512, 1024] and max_width=512
 * Output: 2 MM operations with shapes [512, 512] each, plus concatenation
 *
 * @par Key Difference from Split Tall MM
 * - Split Wide uses **concatenation** to combine results (preserves full output)
 * - Split Tall uses **accumulation** to combine results (sums partial outputs)
 */
class SplitWideMMIsomorphism : public IsomorphismType {
  /** @brief Maximum allowed width for matrix multiplication operations. */
  int max_width_;

  /** @brief Whether to split bias and activation operations along with MM. */
  bool split_bias_act_;

 public:
  /**
   * @brief Constructs a SplitWideMMIsomorphism instance.
   *
   * @param input_graph The pattern graph to match against (typically from mm_graph()).
   * @param max_width Maximum allowed width for MM operations.
   * @param split_bias_act If true, also splits bias and activation operations.
   */
  SplitWideMMIsomorphism(const BaseLayerJobGraphType& input_graph, int max_width, bool split_bias_act)
      : IsomorphismType(input_graph), max_width_(max_width), split_bias_act_(split_bias_act) {}

  /**
   * @brief Returns vertex comparison function for isomorphism matching.
   * @return Function that matches unlocked VirtualNode vertices.
   */
  VertexCompFunction vertex_comp_function() { return is_base_layer(); }

  /**
   * @brief Validates whether a discovered isomorphism should be transformed.
   *
   * Checks if the matched MM operation exceeds the maximum width constraint.
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The discovered isomorphism mapping.
   * @return true if the MM operation is oversized and should be split.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    auto applied_graph = apply_isomorphism_to_graph(graph, isomorphism);
    return check_if_oversize(applied_graph, max_width_, tw::WIDE);
  }

  /**
   * @brief Extends the isomorphism to include bias and activation vertices.
   *
   * When split_bias_act is enabled, this method extends the isomorphism mapping
   * to include optional bias addition and activation function vertices that follow
   * the MM operation. This allows the transformation to split these operations
   * along with the MM operation.
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The discovered isomorphism mapping.
   * @return Extended isomorphism including bias/activation vertices, or original if not applicable.
   *
   * @par Extension Process
   * 1. Checks if split_bias_act is enabled and isomorphism is valid
   * 2. Identifies the MM vertex from the isomorphism
   * 3. Searches outgoing edges for bias addition (constant add)
   * 4. Searches outgoing edges for activation function
   * 5. Adds found vertices to the isomorphism mapping
   * 6. Adds output vertices to ease edge reconstruction
   *
   * @note The loop runs twice to handle both bias and activation in sequence.
   */
  IsoMap specialize_isomorphism(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    if (!split_bias_act_ || !is_isomorphism_valid(graph, isomorphism))
      return isomorphism;
    auto applied_graph = apply_isomorphism_to_graph(graph, isomorphism);
    mmVertices mm_vertices = identify_mm_vertices(applied_graph);
    VertexDescriptor last_vertex = isomorphism.at(mm_vertices.mm_vertex)[0];
    int last_iso_key = 3;
    IsoMap new_isomorphism = isomorphism;
    for (int _ = 0; _ < 2; _++) {
      for (auto e : b::make_iterator_range(b::out_edges(last_vertex, graph))) {
        VertexDescriptor trg = b::target(e, graph);
        if (VertexDescriptor io = check_if_constant_add(trg, graph); io != -1) {
          new_isomorphism[last_iso_key++] = {io};
          new_isomorphism[last_iso_key++] = {trg};
          last_vertex = trg;
          break;
        }
        if (check_if_activation(trg, graph)) {
          new_isomorphism[last_iso_key++] = {trg};
          last_vertex = trg;
          break;
        }
      }
    }
    // Add targets of isomorphism to isomorphism to ease edge reconstruction
    for (auto e : b::make_iterator_range(b::out_edges(last_vertex, graph))) {
      VertexDescriptor trg = b::target(e, graph);
      new_isomorphism[last_iso_key++] = {trg};
    }
    return new_isomorphism;
  }

  /**
   * @brief Constructs the transformed graph with split MM operations.
   *
   * This is the main transformation method that:
   * 1. Identifies the MM operation and its input/weight/bias/activation vertices
   * 2. Calculates how to split the operation based on max_width
   * 3. Creates slice operations for weight tensors (and optionally bias)
   * 4. Creates new MM operations for each slice (reusing first, cloning rest)
   * 5. Optionally creates new bias and activation operations for each slice
   * 6. Inserts concatenation operation to combine results along width dimension
   * 7. Reconnects edges to route data through the new operations
   *
   * @param input_graph The subgraph extracted from the original graph.
   * @param isomorphism The isomorphism mapping (not modified in this implementation).
   * @return The transformed graph with split operations and concatenation.
   *
   * @post The original MM vertex is cleared and reused for the first split.
   * @post New slice, MM, bias, activation, and concatenation vertices are added.
   *
   * @par Split Calculation
   * The method divides the width dimension as evenly as possible, with
   * remainder elements distributed to the first splits (e.g., width=10,
   * max_width=3 produces splits of [4, 3, 3]).
   *
   * @par Vertex Reuse Strategy
   * - First split: Reuses original MM/bias/activation vertices (cleared but not removed)
   * - Subsequent splits: Creates new cloned vertices
   * - This preserves vertex descriptors for the first split, simplifying edge reconnection
   *
   * @par Concatenation
   * Results are concatenated along dimension 1 (width dimension) using aten::cat.
   * Each split's output is connected to the concat operation with argument tag "tensors[i]".
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType ret_graph = input_graph;
    auto [mm_vertex, input_vertex, weight_vertex, bias_vertex, bias_io_vertex, activation_vertex] = identify_mm_vertices(ret_graph, true);
    auto mm_node = std::dynamic_pointer_cast<Job>(ret_graph[mm_vertex]);
    auto input_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[input_vertex]);
    auto weight_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[weight_vertex]);
    auto bias_node = (bias_vertex != ULONG_MAX && split_bias_act_) ? std::dynamic_pointer_cast<Job>(ret_graph[bias_vertex]) : nullptr;
    auto activation_node =
        (activation_vertex != ULONG_MAX && split_bias_act_) ? std::dynamic_pointer_cast<Job>(ret_graph[activation_vertex]) : nullptr;
    bool is_dense = (mm_node->opName() == "trace_ops::dense_layer");
    int width_dim = is_dense ? 0 : 1;
    int height_dim = is_dense ? 1 : 0;
    int out_width = static_cast<int>(weight_node->tensorSizes(0)[width_dim]);
    int inp_height = static_cast<int>(weight_node->tensorSizes(0)[height_dim]);

    std::vector<int> n_splits((int)ceil((double)(out_width) / (double)max_width_), 0);  // Number of tiles required for wide layer
    int split = 0;
    int base_split_len = out_width / n_splits.size();  // Divide weights evenly among tiles
    for (; split < out_width % n_splits.size(); split++)
      n_splits[split] = base_split_len + 1;
    for (; split < n_splits.size(); split++)
      n_splits[split] = base_split_len;

    std::vector<std::vector<std::shared_ptr<VirtualNode>>> layers;
    int current_offset = 0;
    // Update the sizes of the original nodes. These will be used for the first split. Subsequent splits will clone these nodes.
    mm_node->tensorSizes({{mm_node->tensorSizes(0).at(0), n_splits[0]}});
    if (bias_node)
      bias_node->tensorSizes({{bias_node->tensorSizes(0).at(0), n_splits[0]}});
    if (activation_node)
      activation_node->tensorSizes({{activation_node->tensorSizes(0).at(0), n_splits[0]}});
    for (int offset : n_splits) {
      layers.push_back(std::vector<std::shared_ptr<VirtualNode>>());
      TensorSizes weight_shape = is_dense ? TensorSizes({{offset, inp_height}}) : TensorSizes({{inp_height, offset}});
      auto weight_slice_node = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                             arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                            {"dim", {"int", false, py::int_(width_dim)}},
                                                                            {"start", {"int", false, py::int_(current_offset)}},
                                                                            {"end", {"int", false, py::int_(current_offset + offset)}}}),
                                                             weight_shape);  // weight
      layers.back().push_back(weight_slice_node);
      if (layers.size() > 1) {  // first split reuses the original node; clones go here
        std::shared_ptr<Job> mm_job = std::dynamic_pointer_cast<Job>(mm_node->clone());
        mm_job->tensorSizes({{mm_job->tensorSizes(0).at(0), offset}});
        layers.back().push_back(mm_job);
      }
      if (bias_node) {
        auto bias_slice_node = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                             arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                            {"dim", {"int", false, py::int_(width_dim)}},
                                                                            {"start", {"int", false, py::int_(current_offset)}},
                                                                            {"end", {"int", false, py::int_(current_offset + offset)}}}),
                                                             tensor_size_init({{offset}}));  // bias
        layers.back().push_back(bias_slice_node);
        if (layers.size() > 1) {
          std::shared_ptr<Job> bias_job = std::dynamic_pointer_cast<Job>(bias_node->clone());
          bias_job->tensorSizes({{bias_job->tensorSizes(0).at(0), offset}});
          layers.back().push_back(bias_job);
        }
      }
      if (activation_node && layers.size() > 1) {
        std::shared_ptr<Job> activation_job = std::dynamic_pointer_cast<Job>(activation_node->clone());
        activation_job->tensorSizes({{activation_job->tensorSizes(0).at(0), offset}});
        layers.back().push_back(activation_job);
      }
      current_offset += offset;
    }
    auto concat_layer = std::make_shared<VirtualNode>(
        -1, "aten::cat", "none", arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", false, py::int_(1)}}}),
        tensor_size_init({{mm_node->tensorSizes(0)[0], out_width}}));  // concat
    VertexDescriptor concat_vertex = b::add_vertex(concat_layer, ret_graph);
    for (VertexDescriptor v : b::make_iterator_range(b::vertices(ret_graph)))
      if (b::out_degree(v, ret_graph) == 0)  // is leaf
        for (EdgeDescriptor e : b::make_iterator_range(b::in_edges(v, ret_graph)))
          ghl::update_edge_source(b::source(e, ret_graph), concat_vertex, v, ret_graph);

    b::clear_vertex(mm_vertex, ret_graph);
    if (bias_vertex != ULONG_MAX)
      b::clear_vertex(bias_vertex, ret_graph);
    if (activation_vertex != ULONG_MAX)
      b::clear_vertex(activation_vertex, ret_graph);
    int idx = 0;
    for (const auto& layer_group : layers) {
      int layer_group_idx = 0;
      VertexDescriptor split_weight_vertex = b::add_vertex(layer_group.at(layer_group_idx++), ret_graph);
      VertexDescriptor mm_layer_vertex = (idx > 0) ? b::add_vertex(layer_group.at(layer_group_idx++), ret_graph) : mm_vertex;
      b::add_edge(weight_vertex, split_weight_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
      b::add_edge(split_weight_vertex, mm_layer_vertex, std::make_shared<Dependency>(-1, "mat2"), ret_graph);
      b::add_edge(input_vertex, mm_layer_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
      VertexDescriptor last_vertex = mm_layer_vertex;
      if (bias_node) {
        VertexDescriptor split_bias_vertex = b::add_vertex(layer_group.at(layer_group_idx++), ret_graph);
        VertexDescriptor bias_layer_vertex = (idx > 0) ? b::add_vertex(layer_group.at(layer_group_idx++), ret_graph) : bias_vertex;
        b::add_edge(bias_io_vertex, split_bias_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
        b::add_edge(split_bias_vertex, bias_layer_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
        b::add_edge(mm_layer_vertex, bias_layer_vertex, std::make_shared<Dependency>(-1, "other"), ret_graph);
        last_vertex = bias_layer_vertex;
      }
      if (activation_node) {
        VertexDescriptor act_vertex = (idx > 0) ? b::add_vertex(layer_group.at(layer_group_idx++), ret_graph) : activation_vertex;
        b::add_edge(last_vertex, act_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
        last_vertex = act_vertex;
      }
      b::add_edge(last_vertex, concat_vertex, std::make_shared<Dependency>(-1, std::format("tensors[{}]", idx)), ret_graph);
      idx++;
    }
    return ret_graph;
  }

  /**
   * @brief Defines edge reconnection logic after splitting wide.
   *
   * Reconnects edges to route data through the new split operations:
   * - Incoming edges: Connect to the appropriate input vertices (input_vertex, weight_vertex, bias_io_vertex)
   * - Outgoing edges: Connect from the concatenation vertex (final output)
   *
   * @return Edge reconstruction function that reconnects the split wide MM operations.
   *
   * @note The actual edge reconnection is handled within construct_desired_graph,
   *       so this function primarily handles external edges to/from the isomorphism.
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

namespace split_wide_mm_register {
/**
 * @brief Factory function to create a SplitWideMMIsomorphism instance.
 *
 * Creates an isomorphism with the standard MM pattern graph and the specified
 * width constraint and bias/activation splitting behavior.
 *
 * @param max_width Maximum allowed width for MM operations.
 * @param split_bias_act If true, also splits bias and activation operations.
 * @return Shared pointer to the created isomorphism.
 */
std::shared_ptr<SplitWideMMIsomorphism> split_wide_mm_isomorphism(int max_width, bool split_bias_act) {
  BaseLayerJobGraphType input_graph = mm_graph();
  return std::make_shared<SplitWideMMIsomorphism>(input_graph, max_width, split_bias_act);
}

/**
 * @brief Factory function for creating split_wide_mm isomorphism from Python kwargs.
 *
 * Extracts parameters from Python keyword arguments and creates a
 * SplitWideMMIsomorphism instance.
 *
 * @param kwargs Python keyword arguments containing:
 *               - "max_width" (int, required): Maximum width constraint
 *               - "split_bias_act" (bool, required): Whether to split bias/activation
 * @return Shared pointer to the created isomorphism.
 *
 * @par Example Usage (from Python)
 * @code
 * apply_isomorphism(graph, "split_wide_mm",
 *                   max_width=512,
 *                   split_bias_act=True)
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return split_wide_mm_isomorphism(kwargs["max_width"].cast<int>(), kwargs["split_bias_act"].cast<bool>());
};

/**
 * @brief Registers the split_wide_mm isomorphism in the global registry.
 *
 * This macro invocation registers the isomorphism under the name "split_wide_mm",
 * making it available for use via apply_isomorphism() and in transformation
 * pipeline YAML files.
 *
 * @see REGISTER_ISOMORPHISM
 * @see register_isomorphism.h
 */
REGISTER_ISOMORPHISM("split_wide_mm")
}  // namespace split_wide_mm_register