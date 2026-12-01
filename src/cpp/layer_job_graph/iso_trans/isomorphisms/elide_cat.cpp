/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file elide_cat.cpp
 * @brief Isomorphism for eliminating redundant concatenation-slice patterns.
 *
 * This file implements an isomorphism that identifies and removes redundant
 * concatenation operations followed by slice operations. When a concatenation
 * operation's outputs are immediately sliced back into their original components,
 * the cat-slice pair can be eliminated by directly connecting inputs to outputs.
 *
 * The transformation pattern:
 * - Input: cat(A, B, C) → slice[0] → X, slice[1] → Y, slice[2] → Z
 * - Output: A → X, B → Y, C → Z (cat and slices removed)
 *
 *
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../utils/regex.h"
#include "../../edge.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class ElideCatIsomorphism
 * @brief Isomorphism that eliminates redundant concatenation-slice patterns.
 *
 * This isomorphism identifies concatenation operations where:
 * 1. The number of inputs equals the number of outputs
 * 2. All outputs are slice operations on the same dimension as the concatenation
 * 3. The slices partition the concatenated tensor back into original components
 *
 * When these conditions are met, the cat and slice operations are removed,
 * and inputs are directly connected to their corresponding outputs.
 *
 * @par Example Transformation
 * Before:
 * @code
 * A ──┐
 * B ──┼─→ cat(dim=0) ──┬─→ slice[0:1] ─→ X
 * C ──┘                ├─→ slice[1:2] ─→ Y
 *                      └─→ slice[2:3] ─→ Z
 * @endcode
 *
 * After:
 * @code
 * A ─────────────────────→ X
 * B ─────────────────────→ Y
 * C ─────────────────────→ Z
 * @endcode
 */
class ElideCatIsomorphism : public IsomorphismType {

 public:
  /**
   * @brief Constructs an ElideCatIsomorphism with the given input graph.
   *
   * @param input_graph The graph to search for cat-slice patterns.
   */
  explicit ElideCatIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  /**
   * @brief Defines vertex matching criteria for elide-able concatenation operations.
   *
   * Returns a comparison function that matches vertices representing concatenation
   * operations that can be eliminated. A cat operation is elide-able if:
   * 1. It matches the operation name (aten::cat)
   * 2. Number of inputs equals number of outputs
   * 3. All outputs are slice operations on the same dimension as the cat
   *
   * @return Vertex comparison function that checks for elide-able cat operations.
   *
   * @note Uses matched_op_name() to check operation name equality.
   * @note Checks both in-degree and out-degree to ensure balanced input/output.
   */
  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const VertexDescriptor v1, const VertexDescriptor v2) {
      auto cat_op = std::dynamic_pointer_cast<VirtualNode>(G2[v2]);
      // Return false if not cat or the number of cat inputs doesn't equal its outputs
      if (!matched_op_name()(G1, G2, v1, v2) || b::in_degree(v2, G2) != b::out_degree(v2, G2))
        return false;
      int cat_dim = py::cast<int>(cat_op->inputArgument("dim").constantValue());
      // Return true if all of the cat outputs are slices and the slice is on the same dimension as the cat dim
      auto [edge_b, edge_e] = b::out_edges(v2, G2);
      return std::all_of(edge_b, edge_e, [&cat_dim, &G2](const EdgeDescriptor& edge) {
        auto trg = std::dynamic_pointer_cast<VirtualNode>(G2[b::target(edge, G2)]);
        return trg->opName() == "aten::slice.Tensor" && cat_dim == py::cast<int>(trg->inputArgument("dim").constantValue());
      });
    };
  }

  /**
   * @brief Specializes the isomorphism to include all related vertices.
   *
   * Extends the initial isomorphism mapping to include:
   * 1. All input vertices to the cat operation (in concatenation order)
   * 2. The cat vertex itself
   * 3. All output slice vertices (in ascending slice order)
   *
   * The specialized mapping structure:
   * - Indices [0, n-1]: Input vertices (ordered by cat index)
   * - Index [n]: Cat vertex
   * - Indices [n+1, 2n]: Output slice vertices (ordered by slice start position)
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The initial isomorphism mapping (contains only cat vertex).
   * @return Extended isomorphism mapping including all inputs and outputs.
   *
   * @note Uses extract_index_if_exists() to parse concatenation indices from edge tags.
   * @note Sorts output slices by their start position to maintain correct ordering.
   */
  IsoMap specialize_isomorphism(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    IsoMap new_isomorphism;
    VertexDescriptor cat_v = isomorphism.at(0)[0];
    // Add the cat input vertices in order of concatenation
    for (EdgeDescriptor edge : b::make_iterator_range(b::in_edges(cat_v, graph))) {
      std::string arg_tag = std::static_pointer_cast<Dependency>(graph[edge])->argumentTag();
      int cat_idx = extract_index_if_exists(arg_tag);
      new_isomorphism[cat_idx] = {b::source(edge, graph)};
    }
    // Add cat vertex
    new_isomorphism[new_isomorphism.size()] = {cat_v};
    VertexDescriptor base_output_vertex = new_isomorphism.size();
    std::map<int, VertexDescriptor> slices;
    // Add the cat output vertices (slices) in ascending order
    for (EdgeDescriptor edge : b::make_iterator_range(b::out_edges(cat_v, graph))) {
      auto slice = std::dynamic_pointer_cast<VirtualNode>(graph[b::target(edge, graph)]);
      int start = py::cast<int>(slice->inputArguments().at("start").constantValue());
      slices[start] = b::target(edge, graph);
    }
    for (auto [_, v] : slices) {
      new_isomorphism[base_output_vertex] = {v};
      base_output_vertex++;
    }
    return new_isomorphism;
  }

  /**
   * @brief Constructs the transformed graph with cat-slice pattern removed.
   *
   * Creates a new graph containing only the input vertices (without cat or slices).
   * The isomorphism mapping is updated to associate each new vertex with both:
   * 1. Its corresponding input vertex
   * 2. Its corresponding output slice vertex
   *
   * This dual mapping enables the edge reconstruction function to correctly
   * connect external edges that were previously connected to the slices.
   *
   * @param input_graph The matched subgraph to transform.
   * @param isomorphism The isomorphism mapping (updated with new vertex mappings).
   * @return The transformed graph containing only input vertices.
   *
   * @note The cat vertex is mapped to index -1 in the updated isomorphism.
   * @note Each new vertex maps to two old vertices: input and corresponding slice.
   * @note Uses bit shift (>> 1) to calculate number of input/output pairs.
   * @note Honestly no idea if this works at this point :).
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType new_graph;
    unsigned long num_inout = isomorphism.size() >> 1;
    IsoMap old_iso = isomorphism;
    isomorphism.clear();
    isomorphism[-1].push_back(old_iso[num_inout][0]);
    for (VertexDescriptor old_v = 0; old_v < num_inout; old_v++) {
      VertexDescriptor i_v = b::add_vertex(input_graph[old_v], new_graph);
      isomorphism[i_v].push_back(old_iso[i_v][0]);
      isomorphism[i_v].push_back(old_iso[i_v + num_inout + 1][0]);
    }
    return new_graph;
  }

  /**
   * @brief Provides edge reconstruction rules for connecting the transformed subgraph.
   *
   * Returns a function that reconnects external edges after removing the cat-slice
   * pattern. The function:
   * 1. Connects all incoming edges to their corresponding new vertices
   * 2. Connects all outgoing edges from their corresponding new vertices
   *
   * @return Function for reconstructing edges after transformation.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
              const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>&,
              const std::vector<VertexDescriptor>&, BaseLayerJobGraphType& graph) {
      for (auto& [src, _old_trg, new_trg, i_edge_properties] : external_incoming_edges) {
        boost::add_edge(src, new_trg, i_edge_properties, graph);
      }
      for (auto& [trg, _old_src, new_src, o_edge_properties] : external_outgoing_edges) {
        boost::add_edge(new_src, trg, o_edge_properties, graph);
      }
    };
  }
};

namespace elide_cat_register {
/**
 * @brief Factory function for creating ElideCatIsomorphism instances.
 *
 * Creates a minimal pattern graph with a single aten::cat vertex and returns
 * an ElideCatIsomorphism instance initialized with that pattern.
 *
 * @return Shared pointer to a new ElideCatIsomorphism instance.
 *
 * @note The pattern graph contains only the cat operation; inputs and outputs
 *       are discovered and added during the specialization phase.
 */
std::shared_ptr<ElideCatIsomorphism> elide_cat_isomorphism() {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<VirtualNode>(-1, "aten::cat");
  b::add_vertex(job, input_graph);
  return std::make_shared<ElideCatIsomorphism>(input_graph);
}

/**
 * @brief Isomorphism factory function for registration system.
 *
 * Lambda function that creates ElideCatIsomorphism instances. This function
 * is registered in the global isomorphism map and can be retrieved by name.
 *
 * @param kwargs Python keyword arguments (unused for this isomorphism).
 * @return Shared pointer to a new ElideCatIsomorphism instance.
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return elide_cat_isomorphism();
};

REGISTER_ISOMORPHISM("elide_cat")
}  // namespace elide_cat_register