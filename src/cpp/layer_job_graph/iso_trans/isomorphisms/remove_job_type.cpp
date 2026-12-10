/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file remove_job_type.cpp
 * @brief Isomorphism for removing jobs of a specific type from the graph.
 *
 * This file implements an isomorphism that identifies and removes all jobs
 * matching a specified operation name. The removal process bypasses the
 * matched jobs by directly connecting their predecessors to their successors,
 * effectively eliminating the jobs from the computation graph.
 *
 * The isomorphism only matches jobs that have exactly one input edge and one
 * output edge, ensuring safe removal without complex edge reconnection logic.
 *
 * @see apply_isomorphism.h
 * @see register_isomorphism.h
 */

#include "../../../jobs/job.h"
#include "common/edge_comp_functions.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class RemoveJobTypeIsomorphism
 * @brief Isomorphism for removing jobs with a specific operation name.
 *
 * This isomorphism identifies jobs matching a target operation name and
 * removes them from the graph by connecting their input directly to their
 * output. The transformation only applies to jobs with exactly one incoming
 * edge and one outgoing edge.
 *
 * The matching criteria enforced by vertex_comp_function():
 * - Operation name matches the target operation
 * - Job has exactly one input edge
 * - Job has exactly one output edge
 *
 * The transformation process:
 * 1. Discovers all matching jobs in the graph
 * 2. For each match, constructs an empty replacement graph
 * 3. Reconnects the predecessor directly to the successor
 * 4. Removes the matched job from the graph
 *
 * @par Example Usage
 * From Python via transformation pipeline YAML:
 * @code
 * - apply_isomorphism:
 *     import: tracesim.trace_bindings
 *     arguments:
 *       - layer_job_graph
 *       - "remove_job_type"
 *       - job_type: "aten::clone"
 * @endcode
 *
 * @note This isomorphism is typically used to remove no-op or redundant
 *       operations from the graph after other transformations.
 * @see remove_job_type()
 */
class RemoveJobTypeIsomorphism : public IsomorphismType {

 public:
  /**
   * @brief Constructs a RemoveJobTypeIsomorphism with the pattern graph.
   *
   * @param input_graph The pattern graph containing a single job vertex
   *                    with the target operation name.
   */
  explicit RemoveJobTypeIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  /**
   * @brief Defines vertex matching criteria for job removal.
   *
   * Returns a function that matches vertices based on:
   * - Operation name matches the pattern job's operation name
   * - Vertex has exactly one incoming edge
   * - Vertex has exactly one outgoing edge
   *
   * @return Vertex comparison function for isomorphism discovery.
   *
   * @note The single input/output edge constraints ensure safe removal
   *       without complex edge reconnection logic.
   */
  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const VertexDescriptor v1, const VertexDescriptor v2) {
      return matched_op_name()(G1, G2, v1, v2) && single_input_edge()(G1, G2, v1, v2) && single_output_edge()(G1, G2, v1, v2);
    };
  }

  /**
   * @brief Constructs the replacement graph (empty for removal).
   *
   * Returns an empty graph, indicating that the matched job should be
   * removed without replacement. Edge reconnection is handled by
   * reconstruct_edges_function().
   *
   * @param input_graph The subgraph containing the matched job.
   * @param isomorphism The isomorphism mapping from pattern to target.
   * @return Empty graph indicating job removal.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType empty_graph;
    return empty_graph;
  }

  /**
   * @brief Defines edge reconnection logic after job removal.
   *
   * Returns a function that bypasses the removed job by connecting its
   * predecessor directly to its successor. The function extracts the single
   * incoming and outgoing edges (guaranteed by vertex_comp_function) and
   * creates a direct edge between the source and target vertices.
   *
   * @return Edge reconstruction function that bypasses the removed job.
   *
   * @note The function assumes exactly one incoming and one outgoing edge,
   *       as enforced by the vertex matching criteria.
   * @note The outgoing edge properties are preserved in the new direct edge.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
              const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>&,
              const std::vector<VertexDescriptor>&, BaseLayerJobGraphType& graph) {
      auto& [src, _old_trg, _new_trg, i_edge_properties] = external_incoming_edges[0];  // single_input_edge guarentees 1
      auto& [trg, _old_src, _new_src, o_edge_properties] = external_outgoing_edges[0];  // single_output_edge guarentees 1
      b::add_edge(src, trg, o_edge_properties, graph);
    };
  }
};

/**
 * @brief Factory function for creating a RemoveJobTypeIsomorphism.
 *
 * Creates an isomorphism instance configured to remove jobs with the
 * specified operation name. The function constructs a pattern graph
 * containing a single job vertex with the target operation name.
 *
 * @param op_to_remove The operation name to match and remove (e.g., "aten::clone").
 * @return Shared pointer to the configured RemoveJobTypeIsomorphism.
 *
 * @par Example
 * @code
 * auto iso = remove_job_type("aten::clone");
 * apply_isomorphism(graph, iso);
 * @endcode
 *
 * @see RemoveJobTypeIsomorphism
 * @see apply_isomorphism()
 */
std::shared_ptr<RemoveJobTypeIsomorphism> remove_job_type(const std::string& op_to_remove) {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<Job>(-1, op_to_remove);
  boost::add_vertex(job, input_graph);
  return std::make_shared<RemoveJobTypeIsomorphism>(input_graph);
}

namespace {
/**
 * @brief Registration lambda for the remove_job_type isomorphism.
 *
 * This lambda extracts the "job_type" parameter from Python kwargs and
 * creates a RemoveJobTypeIsomorphism instance. It is registered with the
 * global isomorphism map via REGISTER_ISOMORPHISM.
 *
 * @par Python Usage
 * @code
 * apply_isomorphism(graph, "remove_job_type", job_type="aten::clone")
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return remove_job_type(kwargs["job_type"].cast<std::string>());
};

REGISTER_ISOMORPHISM("remove_job_type")
}  // namespace