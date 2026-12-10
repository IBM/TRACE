/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file mm_to_vmm.cpp
 * @brief Isomorphism for converting matrix multiplication chains to vector-matrix multiplication.
 *
 * This file implements an isomorphism that transforms chains of matrix multiplication
 * operations into vector-matrix multiplication (VMM) operations. The transformation
 * splits tall matrices into multiple vector operations, in order to simulate properly on
 * analog crossbar arrays.
 *
 * The isomorphism discovers matrix multiplication jobs with height > 1 and splits
 * them into multiple VMM operations, inserting slice operations before each VMM
 * and a concatenation operation to reassemble the results.
 *
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../edge.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

namespace b = boost;
// using IsoMap = IsoMap;

/**
 * @class MMToVMMIsomorphism
 * @brief Isomorphism that converts matrix multiplication chains to vector-matrix multiplications.
 *
 * This isomorphism identifies matrix multiplication operations (aten::mm or trace_ops::dense_layer)
 * with output height > 1 and transforms them into chains of vector-matrix multiplications.
 * Each row of the input matrix is processed separately, and the results are concatenated.
 *
 * The transformation process:
 * 1. Discovers MM operations with 2D output tensors where height != 1
 * 2. Traces backward through the graph to find all dependent MM operations
 * 3. Splits each MM operation into multiple VMM operations (one per row)
 * 4. Inserts slice operations to extract individual rows
 * 5. Inserts a concatenation operation to reassemble the output
 *
 * @warning The edge reconstruction logic assumes simple graph structures and may
 *          break with more complex dependency patterns (see line 139 comment).
 */
class MMToVMMIsomorphism : public IsomorphismType {
 public:
  /**
   * @brief Constructs an MMToVMMIsomorphism with the given input graph.
   *
   * @param input_graph The graph to search for matrix multiplication patterns.
   */
  MMToVMMIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  /**
   * @brief Defines vertex matching criteria for matrix multiplication operations.
   *
   * Returns a comparison function that matches vertices representing matrix
   * multiplication jobs (aten::mm or trace_ops::dense_layer operations).
   *
   * @return Vertex comparison function that checks for MM operations.
   *
   * @note Only checks the target graph (G2) vertex; pattern graph (G1) vertex is ignored.
   */
  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const VertexDescriptor, const VertexDescriptor v2) {
      auto job2 = std::dynamic_pointer_cast<Job>(G2[v2]);
      bool is_mm = (job2 != nullptr && (job2->opName() == "aten::mm" || job2->opName() == "trace_ops::dense_layer"));
      return is_mm;
    };
  }

  /**
   * @class mm_to_vmm_visitor
   * @brief DFS visitor for tracing matrix multiplication chains backward.
   *
   * This visitor traverses the graph in reverse (following incoming edges) to
   * discover chains of matrix multiplication operations that share the same
   * first dimension (height). The traversal stops early if it encounters a
   * job that doesn't match the expected tensor dimensions.
   */
  class mm_to_vmm_visitor : public boost::default_dfs_visitor {
   public:
    int tensor_dim_;                                 ///< Expected first dimension of tensors in the chain.
    std::vector<VertexDescriptor>& chain_;           ///< Accumulated chain of matching vertices.
    std::vector<b::default_color_type>& color_map_;  ///< DFS color map for traversal control.

    /**
     * @brief Constructs a visitor for discovering MM chains.
     *
     * @param tensor_dim The expected first dimension (height) of tensors in the chain.
     * @param chain Reference to vector for accumulating discovered vertices.
     * @param color_map Reference to DFS color map for early termination.
     */
    explicit mm_to_vmm_visitor(int tensor_dim, std::vector<VertexDescriptor>& chain, std::vector<b::default_color_type>& color_map)
        : tensor_dim_(tensor_dim), chain_(chain), color_map_(color_map) {}

    /**
     * @brief Called when a vertex is discovered during DFS traversal.
     *
     * Checks if the discovered vertex is a Job with matching tensor dimensions.
     * If dimensions don't match, terminates the search early by marking all
     * vertices as visited (black).
     *
     * @param v The vertex being discovered.
     * @param g The reverse graph being traversed.
     */
    void discover_vertex(VertexDescriptor v, const b::reverse_graph<BaseLayerJobGraphType>& g) {
      if (auto job = std::dynamic_pointer_cast<Job>(g[v]);
          job == nullptr || job->tensorSizes(0).size() != 2 || job->tensorSizes(0)[0] != tensor_dim_) {
        for (auto& c : color_map_)  // Exit early
          c = b::black_color;
        return;
      }
      chain_.push_back(v);
    }
  };

  /**
   * @brief Updates the isomorphism mapping and subgraph pattern for a
   * split chain found using the mm_to_vmm_visitor DFS search.
   *
   * Creates a new pattern subgraph with vertices corresponding to each job in
   * the split chain, connected sequentially. The isomorphism mapping associates
   * each pattern vertex with its corresponding target vertex.
   *
   * @param sg The subgraph pattern to update (cleared and rebuilt).
   * @param split_chain Vector of vertices representing the MM chain to split.
   * @return Isomorphism mapping from pattern vertices to target vertices.
   *
   * @note Clears the input subgraph before rebuilding it.
   */
  static IsoMap update_iso_and_subgraph(BaseLayerJobGraphType& sg, const std::vector<VertexDescriptor>& split_chain) {
    IsoMap replacement_iso;
    sg.clear();
    VertexDescriptor previous_vertex = (VertexDescriptor)-1;
    for (std::size_t i = 0; i < split_chain.size(); i++) {
      auto job = std::make_shared<Job>();
      VertexDescriptor current_vertex = boost::add_vertex(job, sg);
      if (i > 0) {
        boost::add_edge(previous_vertex, current_vertex, std::make_shared<Dependency>(-1, "self"), sg);
      }
      replacement_iso[current_vertex].push_back(split_chain[i]);
      previous_vertex = current_vertex;
    }
    return replacement_iso;
  }

  /**
   * @brief Validates whether a discovered isomorphism should be transformed.
   *
   * Checks if the matrix multiplication operation has a 2D output tensor with
   * height > 1. Operations with height == 1 are already vector operations and
   * don't need transformation.
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The discovered isomorphism mapping.
   * @return true if the operation should be transformed (height > 1), false otherwise.
   *
   * @throws errors::NotImplemented If the output tensor is not 2-dimensional.
   *
   * @note Assumes the first vertex in the isomorphism is the MM operation to check.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    TensorSize tensor_size = std::dynamic_pointer_cast<Job>(graph[isomorphism.at(0)[0]])->tensorSizes(0);
    if (tensor_size.size() != 2)
      throw errors::NotImplemented("In what situation is the output tensor of an aten::mm not of 2 dimensions?");
    return tensor_size[0] != 1;
  }

  /**
   * @brief Discovers matrix multiplication chains suitable for VMM transformation.
   *
   * Overrides the base discover method to find MM operations and trace backward
   * through the graph to identify complete chains of dependent MM operations
   * with matching tensor dimensions.
   *
   * @param sg The pattern subgraph (updated with discovered chain structure).
   * @param g The target graph to search.
   * @param first If true, stop after finding the first valid isomorphism.
   * @param nonoverlapping If true, ensure discovered isomorphisms don't overlap.
   * @param use_vf3 If true, use VF3 algorithm; otherwise use VF2.
   * @param is_isomorphism_valid_ Custom validation function assigned to above is_isomorphism_valid
   * @param specialize_isomorphism_ Optional custom specialization function, not used here
   * @return Vector containing at most one isomorphism mapping for the discovered chain.
   *
   * @note Returns empty vector if no valid MM operations are found.
   * @note Only returns the first discovered chain, even if multiple exist.
   * @note In reality, proper way to expand the isomorphism is with specialize_isomorphism, which
   * isn't used in this older isomorphism.
   */
  std::vector<IsoMap> discover(BaseLayerJobGraphType& sg, const BaseLayerJobGraphType& g, bool first, bool nonoverlapping, bool use_vf3,
                               IsIsomorphismValidFunction is_isomorphism_valid_,  // NOSONAR
                               SpecializeIsoFunction specialize_isomorphism_) {   // NOSONAR
    // Find all mm jobs
    std::vector<IsoMap> isos =
        IsomorphismType::discover(sg, g, first, nonoverlapping, use_vf3, is_isomorphism_valid_, specialize_isomorphism_);
    if (isos.empty())
      return std::vector<IsoMap>();
    IsoMap& iso = isos[0];
    std::vector<VertexDescriptor> split_chain;
    std::vector<boost::default_color_type> color_map(boost::num_vertices(g));
    auto color_map_pmap = boost::make_iterator_property_map(color_map.begin(), boost::get(boost::vertex_index, g));
    auto job = std::dynamic_pointer_cast<Job>(g[iso.at(0)[0]]);
    mm_to_vmm_visitor vis(static_cast<int>(job->tensorSizes(0)[0]), split_chain, color_map);
    b::depth_first_search(g, vis, color_map_pmap, iso[0][0]);
    IsoMap replacement_iso = update_iso_and_subgraph(sg, split_chain);
    return std::vector<IsoMap>{replacement_iso};
  }

  /**
   * @brief Constructs the transformed graph with VMM operations.
   *
   * Creates a new graph where each MM operation in the chain is split into
   * multiple VMM operations (one per row). For each row:
   * 1. Inserts a slice operation to extract the row
   * 2. Creates a VMM operation with 1xN output dimensions
   * 3. Connects operations sequentially
   * Finally, adds a concatenation operation to reassemble the output.
   *
   * @param input_graph The matched subgraph to transform.
   * @param isomorphism The isomorphism mapping (updated with new vertex mappings).
   * @return The transformed graph with VMM operations.
   *
   * @note Assumes the first vertex in input_graph is the primary MM operation.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType new_graph;
    auto vmm_job = std::dynamic_pointer_cast<Job>(input_graph[0]);
    int num_splits = static_cast<int>(vmm_job->tensorSizes(0)[0]);
    int last_dim = static_cast<int>(vmm_job->inputArgument("self").shape()[1]);
    auto old_iso = isomorphism;
    isomorphism.clear();
    auto previous_v = (VertexDescriptor)-1;
    for (int i = 0; i < num_splits; i++) {
      auto slice_job = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                     arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                    {"dim", {"int", false, py::int_(0)}},
                                                                    {"start", {"int", false, py::int_(i)}},
                                                                    {"end", {"int", false, py::int_(i + 1)}}}),
                                                     tensor_size_init({{1, last_dim}}));
      previous_v = boost::add_vertex(slice_job, new_graph);
      for (VertexDescriptor v : b::make_iterator_range(b::vertices(input_graph))) {
        auto split_job = std::dynamic_pointer_cast<Job>(input_graph[v]->clone());
        split_job->tensorSizes({{1, split_job->tensorSizes(0)[1]}});
        VertexDescriptor current_v = b::add_vertex(split_job, new_graph);
        auto new_edge = std::make_shared<Dependency>(-1, "self");
        if (v > 0) {
          auto [edge, edge_exists] = b::edge(v - 1, v, input_graph);
          new_edge->argumentTag(std::static_pointer_cast<Dependency>(input_graph[edge])->argumentTag());
        }
        b::add_edge(previous_v, current_v, new_edge, new_graph);
        isomorphism[current_v] = old_iso[v];
        previous_v = current_v;
      }
    }
    auto last_job = std::dynamic_pointer_cast<Job>(new_graph[previous_v]);
    last_dim = static_cast<int>(last_job->tensorSizes(0)[1]);
    auto concat_layer = std::make_shared<VirtualNode>(
        -1, "aten::cat", "none", arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", true, py::int_(0)}}}),
        tensor_size_init({{num_splits, last_dim}}));
    VertexDescriptor concat_vertex = boost::add_vertex(concat_layer, new_graph);
    for (int i = 0; i < num_splits; i++) {
      b::add_edge((i + 1) * b::num_vertices(input_graph) + i, concat_vertex,
                  std::make_shared<Dependency>(-1, std::format("tensors[{}]", i)), new_graph);
    }
    return new_graph;
  }

  /**
   * @brief Provides edge reconstruction rules for connecting the transformed subgraph.
   *
   * Returns a function that reconnects external edges to the transformed VMM
   * subgraph. Incoming edges with "self" argument tag are connected to slice
   * operations, while other edges connect to VMM operations. All outgoing edges
   * are connected to the final concatenation operation.
   *
   * @return Function for reconstructing edges after transformation.
   *
   * @warning The logic assumes simple graph
   *          structures and may not handle complex dependency patterns correctly.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [*this](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
                   const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>& roots,
                   const std::vector<VertexDescriptor>& leaves, BaseLayerJobGraphType& graph) {
      for (auto& [src, _old_trg, new_trg, i_edge_properties] : external_incoming_edges) {
        if (std::static_pointer_cast<Dependency>(i_edge_properties)->argumentTag() == "self" &&
            std::ranges::find(roots, new_trg - 1) != std::ranges::end(roots))
          boost::add_edge(src, new_trg - 1, i_edge_properties, graph);
        else
          boost::add_edge(src, new_trg, i_edge_properties, graph);
      }
      // Connect all external outgoing edges to last cat (obviously will break under more complicated circumstances)
      std::vector<std::pair<VertexDescriptor, VertexDescriptor>> added;
      for (auto& [trg, _old_src, _new_src, o_edge_properties] : external_outgoing_edges) {
        if (std::ranges::find(added, std::make_pair(trg, leaves[0])) != added.end())
          continue;
        boost::add_edge(leaves[0], trg, o_edge_properties, graph);
        added.push_back({trg, leaves[0]});
      }
    };
  }
};

namespace register_mm_to_vmm {
/**
 * @brief Factory function for creating MMToVMMIsomorphism instances.
 *
 * Creates a minimal pattern graph with a single Job vertex and returns
 * an MMToVMMIsomorphism instance initialized with that pattern.
 *
 * @return Shared pointer to a new MMToVMMIsomorphism instance.
 *
 * @note The pattern graph is minimal; actual pattern matching is done
 *       by the vertex_comp_function() which checks for MM operations.
 */
std::shared_ptr<MMToVMMIsomorphism> mm_to_vmm_isomorphism() {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<Job>();
  boost::add_vertex(job, input_graph);
  return std::make_shared<MMToVMMIsomorphism>(input_graph);
}
/**
 * @brief Isomorphism factory function for registration system.
 *
 * Lambda function that creates MMToVMMIsomorphism instances. This function
 * is registered in the global isomorphism map and can be retrieved by name.
 *
 * @param kwargs Python keyword arguments (unused for this isomorphism).
 * @return Shared pointer to a new MMToVMMIsomorphism instance.
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return mm_to_vmm_isomorphism();
};

REGISTER_ISOMORPHISM("mm_to_vmm")
}  // namespace register_mm_to_vmm
