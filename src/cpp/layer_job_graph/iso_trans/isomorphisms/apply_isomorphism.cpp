/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file apply_isomorphism.cpp
 * @brief Implementation of isomorphism retrieval and application functions.
 *
 * This file implements the core logic for discovering, validating, and
 * applying graph isomorphisms to TRACE layer job graphs. It provides both
 * standard validation and job-mapping-based validation strategies.
 */

#include "apply_isomorphism.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../system/implementor.h"
#include "../../../system/system.h"
#include "../../layer_job_graph.h"
#include "register_isomorphism.h"

using IsoMap = std::map<LayerJobGraph::VertexDescriptor, std::vector<LayerJobGraph::VertexDescriptor>>;
using IsIsomorphismValidFunction = std::function<bool(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism)>;

std::shared_ptr<IsomorphismType> get_isomorphism(const std::string& isomorphism_name, const py::kwargs& kwargs) {
  auto isomorphisms = get_isomorphism_map();
  if (auto it = isomorphisms.find(isomorphism_name); it != isomorphisms.end()) {
    auto isomorphism = it->second(kwargs);
    return isomorphism;
  } else {
    spdlog::error("Invalid isomorphism name: {}", isomorphism_name);
    exit(1);
  }
}

/**
 * @brief Creates a validation function that filters isomorphisms by job mapping.
 *
 * Returns a validation function that checks whether an isomorphism, when applied,
 * produces at least one job with the specified mapping name. This is used in the
 * lower_layers_to_jobs to apply mapping specific isomorphisms.
 *
 * The validation process:
 * 1. Creates a copy of the input graph
 * 2. Checks if the isomorphism passes its own validation criteria on the original graph
 * 3. Applies the isomorphism transformation to the graph copy
 * 4. Searches the transformed graph for jobs with the specified mapping
 * 5. Returns true only if validation passes AND at least one matching job is found
 *
 * @param isomorphism The isomorphism to validate.
 * @param job_mapping The required job mapping name (e.g., "alu_add", "tile_vmm").
 * @return A validation function that can be passed to isomorphism discovery.
 *
 * @par Example
 * @code
 * auto iso = get_isomorphism("expand_sum", kwargs);
 * auto validator = ret_job_is_isomorphism_valid(iso, "alu_add");
 * auto matches = iso->discover(pattern, graph, false, false, true, validator);
 * @endcode
 *
 * @note This function creates a graph copy for each validation check, which may
 *       be expensive for large graphs. The copy is necessary to test the
 *       transformation without modifying the original graph.
 * @see apply_isomorphism()
 * @see lower_layers_to_jobs.cpp
 */
IsIsomorphismValidFunction ret_job_is_isomorphism_valid(std::shared_ptr<IsomorphismType> isomorphism, const std::string& job_mapping) {
  return [isomorphism, job_mapping](const BaseLayerJobGraphType& graph, const IsomorphismType::IsoMap& isomorphism_) {
    BaseLayerJobGraphType graph_copy;
    boost::copy_graph(graph, graph_copy);
    bool valid = isomorphism->is_isomorphism_valid(graph, isomorphism_);
    if (!valid) {
      return false;
    }
    auto applied_graph = isomorphism->apply_isomorphism_to_graph(graph_copy, isomorphism_);
    bool found_job_mapping = false;
    for (auto v : boost::make_iterator_range(boost::vertices(applied_graph))) {
      auto job = std::dynamic_pointer_cast<Job>(applied_graph[v]);
      if (job != nullptr) {
        if (job->mapping() == job_mapping) {
          found_job_mapping = true;
        }
      }
    }
    if (!found_job_mapping) {
      valid = false;
    }
    return valid;
  };
}

void apply_isomorphism(LayerJobGraph& graph, std::shared_ptr<IsomorphismType> isomorphism, std::optional<std::string> job_mapping,
                       bool can_overlap) {
  IsIsomorphismValidFunction is_isomorphism_valid = nullptr;
  if (job_mapping.has_value())
    is_isomorphism_valid = ret_job_is_isomorphism_valid(isomorphism, job_mapping.value());
  while (true) {
    isomorphism->reset_input_graph();
    auto& input_graph = isomorphism->input_graph_;
    auto isomorphisms_ = isomorphism->discover(input_graph, graph.graph(), can_overlap, !can_overlap, true, is_isomorphism_valid);
    if (isomorphisms_.empty()) {
      break;
    }
    std::set<LayerJobGraph::VertexDescriptor, std::greater<>> vertices_to_remove;
    for (auto& isomorphism_ : isomorphisms_) {
      auto inplace_update_function = isomorphism->inplace_update_function();
      if (inplace_update_function.has_value()) {
        (*inplace_update_function)(graph.graph(), isomorphism->input_graph_, isomorphism_);
      } else {
        auto desired_graph = isomorphism->apply_isomorphism_to_graph(graph.graph(), isomorphism_);
        auto constructed_graph = isomorphism->construct_desired_graph(desired_graph, isomorphism_);
        auto new_vertices_to_remove = graph.replace_subgraph(constructed_graph, isomorphism_, isomorphism->reconstruct_edges_function());
        vertices_to_remove.insert(new_vertices_to_remove.begin(), new_vertices_to_remove.end());
      }
    }
    for (auto vertex_to_remove : vertices_to_remove) {
      b::clear_vertex(vertex_to_remove, graph.graph());
      b::remove_vertex(vertex_to_remove, graph.graph());
    }
    graph.topological_sort_longest_path();
    // graph.write_graph("debug/transformed_graph", false);
  }
  graph.topological_sort_longest_path();
}
