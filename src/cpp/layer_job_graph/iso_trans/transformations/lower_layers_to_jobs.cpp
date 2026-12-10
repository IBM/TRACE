/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file lower_layers_to_jobs.cpp
 * @brief Transformation that converts VirtualNodes to concrete Jobs with hardware bindings.
 *
 * This transformation is a critical step in the compilation pipeline that bridges the gap
 * between high-level layer representations and hardware-executable jobs. It performs:
 * 1. Mapping validation: Ensures each layer is mapped to a valid hardware operation
 * 2. Job creation: Converts VirtualNodes to Job objects with hardware resource bindings
 * 3. Transformation application: Applies hardware-specific transformations (e.g., tiling)
 *
 * The transformation operates on a LayerJobGraph after the mapping phase has assigned
 * hardware operations to each layer. It validates these mappings against the system
 * specification and creates executable Job nodes that can be placed and scheduled.
 *
 * @par Pipeline Position
 * This transformation runs after:
 * - `map_jobs` (mapping assignment)
 *
 * And before:
 * - `place_jobs` (hardware node placement)
 * - `insert_transfer_jobs` (data movement insertion)
 *
 * @see apply_transformation.h
 * @see Job
 * @see VirtualNode
 * @see System
 */

#include <magic_enum/magic_enum.hpp>
#include <numeric>
#include <unordered_set>
#include "../../../jobs/job.h"
#include "../../../system/implementor.h"
#include "../../../system/op.h"
#include "../../../system/system.h"
#include "../../layer_job_graph.h"
#include "../isomorphisms/apply_isomorphism.h"
#include "register_transformation.h"

namespace b = boost;

/**
 * @brief Transformation function that lowers VirtualNodes to hardware-bound Jobs.
 *
 * This lambda function implements the core logic for converting abstract layer
 * representations into concrete, hardware-executable jobs. The transformation:
 *
 * 1. **Validates mappings**: Checks that each layer's assigned hardware operation
 *    exists in the system and can execute the layer's operation type
 * 2. **Creates Job nodes**: Replaces VirtualNode objects with Job objects that
 *    include hardware resource bindings and width specifications
 * 3. **Applies hardware transformations**: Invokes operation-specific transformations
 *    (e.g., matrix tiling, adder tree insertion) defined in the system YAML
 *
 * @par Required kwargs Parameters
 * - `layer_job_graph`: LayerJobGraph& - The graph to transform
 * - `system`: System& - Hardware system specification
 * - `mappings`: std::map<long unsigned int, std::string> - Map from layer IDs to hardware op names
 *
 * @par Behavior
 * - Skips GlobalIOLayer nodes (input/output boundaries)
 * - Skips layers without mappings
 * - Warns about unmapped layers (mapping == "none")
 * - Throws if a mapped operation doesn't exist in the system
 * - Throws if a layer's operation type isn't supported by the mapped hardware
 * - Updates the graph in-place, replacing VirtualNodes with Jobs
 * - Performs topological sort after job creation
 * - Applies hardware-specific transformations once per unique mapping
 *
 * @par Hardware Transformations
 * Each hardware operation in the system YAML can specify transformations to apply:
 * @code{.yaml}
 * ops:
 *   tile_vmm:
 *     type: vmm
 *     transformations:
 *       split_tall_mm:
 *         max_height: 512
 *         add_op_name: alu_add
 * @endcode
 *
 * These transformations are applied as isomorphisms to all jobs with the same mapping.
 *
 * @throws errors::NotImplemented If a mapped operation doesn't exist in the system
 * @throws errors::Verify If a layer's operation type isn't supported by the mapped hardware
 *
 * @par Example Usage (via transformation pipeline YAML)
 * @code{.yaml}
 * - apply_transformation:
 *     import: tracesim.trace_bindings
 *     arguments:
 *       - layer_job_graph
 *       - "lower_layers_to_jobs"
 *       - system: system
 *       - mappings: mapping_d
 * @endcode
 *
 * @see apply_transformation()
 * @see Job
 * @see VirtualNode
 * @see System
 * @see Implementor
 */
transformationFunctionSignature lower_layers_to_jobs = [](const py::kwargs& kwargs) {
  LayerJobGraph& graph = kwargs["layer_job_graph"].cast<LayerJobGraph&>();
  System& system = kwargs["system"].cast<System&>();
  const std::map<long unsigned int, std::string> mappings = kwargs["mappings"].cast<std::map<long unsigned int, std::string>>();
  auto base_graph = graph.graph();
  std::vector<std::shared_ptr<Job>> jobs;
  const ImplementationMap& system_implementations = system.implementations();

  // Iterate through all vertices in the graph
  for (auto v : boost::make_iterator_range(boost::vertices(base_graph))) {
    auto layer = std::dynamic_pointer_cast<VirtualNode>(base_graph[v]);

    // Skip GlobalIOLayer nodes (input/output boundaries) and unmapped layers
    if (std::dynamic_pointer_cast<GlobalIOLayer>(layer) || !mappings.contains(layer->id()))
      continue;

    std::string mapped_op = mappings.at(layer->id());

    // Warn about layers explicitly marked as unmapped
    if (mapped_op == "none") {
      spdlog::warn("Layer {} not mapped ...", layer->id());
      continue;
    }

    // Verify the mapped operation exists in the system
    if (!system.ops().contains(mapped_op))
      throw errors::NotImplemented(std::format("{} not implemented in system", mapped_op));

    std::shared_ptr<Implementor> op = system.ops().at(mapped_op);

    // Verify the layer's operation type is supported by the mapped hardware
    if (const std::vector<std::string>& possible_ops = system_implementations.at(op->implements());
        std::ranges::find(possible_ops, layer->opName()) == possible_ops.end())
      throw errors::Verify(std::format("Could not find kernel {} in op {}", layer->opName(), mapped_op));

    // Update the layer's mapping field
    layer->mapping(mapped_op);

    // Create a Job from the VirtualNode with the hardware operation's width
    // TODO: Reconsider job width semantics - should it represent flattened tensor size
    // rather than hardware width? Current approach may not generalize well to N-d tensors.
    auto job = std::make_shared<Job>(layer, op->width());
    job->dynamicDims(layer->dynamicDims());
    jobs.push_back(job);

    // Replace the VirtualNode with the Job in the graph
    base_graph[v] = job;
  }

  // Update the graph with the modified base graph
  graph.set_base_graph(base_graph);
  graph.topological_sort_longest_path();

  // Apply hardware-specific transformations to jobs
  // Process each unique mapping only once to avoid redundant transformations
  std::unordered_set<std::string> processed_mappings;
  for (const auto& job : jobs) {
    if (const std::string& mapping = job->mapping(); !processed_mappings.contains(mapping)) {
      processed_mappings.insert(mapping);

      // Apply all transformations defined for this hardware operation
      for (auto& [transformation_name, transformation_kwargs] : system.ops().at(mapping)->transformations()) {
        spdlog::debug("Applying transformation: {} to jobs with mapping {} ...", transformation_name, mapping);
        transformation_kwargs["system"] = system;
        auto isomorphism = get_isomorphism(transformation_name, transformation_kwargs);
        apply_isomorphism(graph, isomorphism, mapping);
        // Uncomment for debugging: graph.write_graph(std::format("debug/job_graph_{}{}{}", mapping, "::", transformation_name));
      }
    }
  }
};

namespace {
/**
 * @brief Registers the lower_layers_to_jobs transformation with the transformation system.
 *
 * This registration occurs at static initialization time, making the transformation
 * available for invocation via apply_transformation("lower_layers_to_jobs", kwargs).
 */
REGISTER_TRANSFORMATION("lower_layers_to_jobs", lower_layers_to_jobs)
}  // namespace