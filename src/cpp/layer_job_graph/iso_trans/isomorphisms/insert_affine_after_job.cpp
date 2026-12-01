/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file insert_affine_after_job.cpp
 * @brief Isomorphism for inserting affine transformation after a specified job.
 *
 * This file implements an isomorphism that identifies jobs with a specific
 * mapping and inserts an affine transformation (scale and offset) immediately
 * after them. The affine operation is used for AIMC nonlideality correction.
 *
 * The transformation creates a subgraph with:
 * - The original matched job
 * - A scale parameter (initialized to ones)
 * - An offset parameter (initialized to zeros)
 * - An affine job that combines these inputs
 *
 * @see apply_isomorphism.h
 * @see register_isomorphism.h
 */

#include <ATen/ATen.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/zeros.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/torch.h>
#include <magic_enum/magic_enum.hpp>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../system/implementor.h"
#include "../../../system/system.h"
#include "../../edge.h"
#include "common/edge_comp_functions.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class InsertAffineAfterJobIsomorphism
 * @brief Isomorphism for inserting affine transformations after specific jobs.
 *
 * This isomorphism identifies jobs with a target mapping and inserts an affine
 * transformation immediately after them. The affine operation applies a linear
 * transformation: output = scale * input + offset, where scale and offset are
 * parameter tensors.
 *
 * The matching criteria:
 * - Job mapping matches the target job_name
 * - Job has exactly one outgoing edge
 * - Next node is not already an affine with matching dimensions
 *
 * The transformation process:
 * 1. Creates scale parameter (initialized to ones)
 * 2. Creates offset parameter (initialized to zeros)
 * 3. Creates affine job with three inputs: original output, scale, offset
 * 4. Reconnects graph edges to route through the new affine operation
 *
 * @par Example Usage
 * From Python via transformation pipeline YAML:
 * @code
 * - apply_isomorphism:
 *     import: tracesim.trace_bindings
 *     arguments:
 *       - layer_job_graph
 *       - "insert_affine_after_job"
 *       - system: system
 *       - job_name: "tile_vmm"
 *       - affine_op_name: "tile_affine"
 * @endcode
 *
 * @note The affine operation must be supported by the specified hardware op.
 * @note Scale and offset dimensions are derived from the matched job's output dimensions.
 * @see insert_affine_after_job_isomorphism()
 */
class InsertAffineAfterJobIsomorphism : public IsomorphismType {
  std::string job_name_;                             ///< Target job mapping name to match.
  std::shared_ptr<Implementor> affine_implementor_;  ///< Hardware op that implements the affine operation.

 public:
  /**
   * @brief Constructs an InsertAffineAfterJobIsomorphism with pattern and affine implementor.
   *
   * @param input_graph The pattern graph containing a single job vertex with target mapping.
   * @param job_name The job mapping name to match (e.g., "tile_vmm").
   * @param affine_implementor The hardware op that will execute the affine transformation.
   */
  InsertAffineAfterJobIsomorphism(const BaseLayerJobGraphType& input_graph, const std::string& job_name,
                                  std::shared_ptr<Implementor> affine_implementor)
      : IsomorphismType(input_graph), job_name_(job_name), affine_implementor_(affine_implementor) {};

  /**
   * @brief Defines vertex matching criteria based on job mapping.
   *
   * @return Vertex comparison function that matches jobs by mapping name.
   */
  VertexCompFunction vertex_comp_function() { return matched_job_mapping(); }

  /**
   * @brief Defines edge matching criteria (accepts all edges).
   *
   * @return Edge comparison function that always returns true.
   */
  EdgeCompFunction edge_comp_function() { return return_true(); }

  /**
   * @brief Validates that the matched job is suitable for affine insertion.
   *
   * Checks that:
   * - The matched job has exactly one outgoing edge
   * - The job can be cast to Job type
   * - The next node is not already an affine
   *
   * @param graph The graph containing the potential match.
   * @param isomorphism The discovered isomorphism mapping.
   * @return true if affine insertion is valid, false otherwise.
   *
   * @note Returns false if the next node is already an affine to avoid redundant insertions.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    auto original_mm_vertex = isomorphism.at(0)[0];
    if (b::out_degree(original_mm_vertex, graph) != 1)
      return false;
    if (std::dynamic_pointer_cast<Job>(graph[original_mm_vertex]) == nullptr)
      return false;
    // ignore if the next node is already an affine
    auto out_edge = *(b::out_edges(original_mm_vertex, graph).first);
    auto target = std::dynamic_pointer_cast<VirtualNode>(graph[b::target(out_edge, graph)]);
    if (target == nullptr || target->mapping() == affine_implementor_->name())
      return false;

    return true;
  }

  /**
   * @brief Constructs the replacement subgraph with affine transformation.
   *
   * Creates a 4-node subgraph:
   * - Node 0: Clone of the original matched job
   * - Node 1: Scale parameter (aten::ones) with dimensions matching job output
   * - Node 2: Offset parameter (aten::zeros) with dimensions matching job output
   * - Node 3: Affine job that combines all three inputs
   *
   * The scale and offset dimensions are derived from the second dimension of
   * the matched job's output tensor (typically the feature dimension).
   *
   * @param input_graph The matched subgraph from the target graph.
   * @param isomorphism The isomorphism mapping (unused in this implementation).
   * @return The constructed replacement subgraph with affine transformation.
   *
   * @note TODO: The width field handling needs review.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    auto mm_job = std::dynamic_pointer_cast<Job>(input_graph[0]);
    // TODO: revisit the width field
    std::vector<int> scale_offset_size;
    scale_offset_size.push_back(static_cast<int>(mm_job->tensorSizes()[0][1]));
    auto scale_node = std::make_shared<VirtualNode>(-1, "aten::ones", "none",
                                                    arg_init_list({
                                                        {"size", {"List[int]", false, py::cast(scale_offset_size)}},
                                                    }),
                                                    tensor_size_init({{static_cast<int>(mm_job->tensorSizes()[0][1])}}));
    auto offset_node = std::make_shared<VirtualNode>(-1, "aten::zeros", "none",
                                                     arg_init_list({
                                                         {"size", {"List[int]", false, py::cast(scale_offset_size)}},
                                                     }),
                                                     tensor_size_init({{static_cast<int>(mm_job->tensorSizes()[0][1])}}));
    auto new_affine = std::make_shared<Job>(
        -1, "trace_ops::affine", affine_implementor_->name(), affine_implementor_->width(),
        arg_init_list(
            {{"self", {"Tensor", false, py::none()}}, {"scale", {"Tensor", true, py::none()}}, {"offset", {"Tensor", true, py::none()}}}),
        mm_job->tensorSizes());

    BaseLayerJobGraphType new_graph;
    b::add_vertex(std::dynamic_pointer_cast<Job>(input_graph[0])->clone(), new_graph);
    b::add_vertex(scale_node, new_graph);
    b::add_vertex(offset_node, new_graph);
    b::add_vertex(new_affine, new_graph);
    b::add_edge(0, 3, std::make_shared<Dependency>(-1, "self"), new_graph);
    b::add_edge(1, 3, std::make_shared<Dependency>(-1, "scale"), new_graph);
    b::add_edge(2, 3, std::make_shared<Dependency>(-1, "offset"), new_graph);
    return new_graph;
  }

  /**
   * @brief Defines edge reconnection logic after affine insertion.
   *
   * Reconnects edges to route data through the new affine operation:
   * - Incoming edges: Connect to the original job (node 0 in new subgraph)
   * - Outgoing edges: Connect from the affine job (node 3 in new subgraph)
   *
   * The offset "+3" accounts for the affine job being the 4th node (index 3)
   * in the replacement subgraph.
   *
   * @return Edge reconstruction function that routes through the affine operation.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
              const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>&,
              const std::vector<VertexDescriptor>&, BaseLayerJobGraphType& graph) {
      for (auto& [src, _old_trg, new_trg, i_edge_properties] : external_incoming_edges) {
        b::add_edge(src, new_trg, i_edge_properties, graph);
      }
      for (auto& [trg, _old_src, new_src, o_edge_properties] : external_outgoing_edges) {
        b::add_edge(new_src + 3, trg, o_edge_properties, graph);
      }
    };
  }
};

namespace insert_affine_after_job_register {
/**
 * @brief Factory function for creating an InsertAffineAfterJobIsomorphism.
 *
 * Creates an isomorphism instance configured to insert affine transformations
 * after jobs with the specified mapping. The function constructs a pattern
 * graph containing a single job vertex with the target mapping.
 *
 * @param job_mapping The job mapping name to match (e.g., "tile_vmm").
 * @param affine_implementor The hardware op that will execute the affine transformation.
 * @return Shared pointer to the configured InsertAffineAfterJobIsomorphism.
 *
 * @par Example
 * @code
 * auto affine_op = system.ops().at("tile_affine");
 * auto iso = insert_affine_after_job_isomorphism("tile_vmm", affine_op);
 * apply_isomorphism(graph, iso);
 * @endcode
 *
 * @see InsertAffineAfterJobIsomorphism
 * @see apply_isomorphism()
 */
std::shared_ptr<InsertAffineAfterJobIsomorphism> insert_affine_after_job_isomorphism(std::string job_mapping,
                                                                                     std::shared_ptr<Implementor> affine_implementor) {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<Job>(-1, "", job_mapping);
  b::add_vertex(job, input_graph);
  return std::make_shared<InsertAffineAfterJobIsomorphism>(input_graph, job_mapping, affine_implementor);
}

/**
 * @brief Registration lambda for the insert_affine_after_job isomorphism.
 *
 * This lambda extracts parameters from Python kwargs, validates that the
 * specified hardware op can implement the affine operation, and creates an
 * InsertAffineAfterJobIsomorphism instance.
 *
 * Required kwargs:
 * - system: The hardware system specification
 * - job_name: The job mapping name to match
 * - affine_op_name: The hardware op name that implements affine
 *
 * @throws errors::Runtime If the specified op is not found in the system.
 * @throws errors::Verify If the specified op cannot implement trace_ops::affine.
 *
 * @par Python Usage
 * @code
 * apply_isomorphism(graph, "insert_affine_after_job",
 *                   system=system, job_name="tile_vmm", affine_op_name="tile_affine")
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  auto system = kwargs["system"].cast<const System&>();
  auto job_name = kwargs["job_name"].cast<std::string>();
  auto affine_op_name = kwargs["affine_op_name"].cast<std::string>();
  // Check that implementor requested can implement the affine
  if (!system.ops().contains(affine_op_name))
    throw errors::Runtime(std::format("Could not find op {} in system", affine_op_name));
  std::shared_ptr<Implementor> op = system.ops().at(affine_op_name);
  const ImplementationMap& system_implementations = system.implementations();
  const std::vector<std::string>& possible_ops = system_implementations.at(op->implements());
  if (std::ranges::find(possible_ops, "trace_ops::affine") == possible_ops.end())
    throw errors::Verify(std::format("Could not find kernel trace_ops::affine in op {}", affine_op_name));

  return insert_affine_after_job_isomorphism(job_name, system.ops().at(affine_op_name));
};

REGISTER_ISOMORPHISM("insert_affine_after_job")
}  // namespace insert_affine_after_job_register