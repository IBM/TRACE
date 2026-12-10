/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_element_wise_jobs.cpp
 * @brief Isomorphism for splitting element-wise jobs that exceed hardware width constraints.
 *
 * This file implements an isomorphism that splits element-wise operations (e.g., add, mul)
 * into multiple smaller jobs when the total tensor size exceeds the hardware unit's width.
 * The split jobs are then concatenated and reshaped to produce the original output shape.
 *
 * The transformation is applied to jobs with specific mappings (e.g., "alu_add") when
 * their tensor size exceeds the hardware width, enabling execution on width-constrained
 * hardware units.
 *
 * @note This isomorphism has not been used recently and may contain bugs.
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../edge.h"
#include "common/broadcast_concat.h"
#include "register_isomorphism.h"

/**
 * @class SplitElementWiseJobsIsomorphism
 * @brief Isomorphism that splits element-wise jobs exceeding hardware width.
 *
 * This isomorphism identifies element-wise jobs (matched by job mapping names)
 * whose tensor size exceeds the hardware unit's width, and splits them into
 * multiple smaller jobs. The results are concatenated and reshaped to match
 * the original output dimensions.
 *
 * The transformation process:
 * 1. Identifies jobs with specified mappings (e.g., "alu_add")
 * 2. Validates that tensor size exceeds hardware width
 * 3. Splits the job into n_splits smaller jobs
 * 4. Adds concat operation to combine results
 * 5. Adds reshape operation to restore original tensor shape
 *
 * @par Example
 * A job with tensor size [1024] on hardware with width 256 would be split into:
 * - 4 jobs of size [256] each
 * - 1 concat operation combining the 4 results
 * - 1 reshape operation to restore [1024] shape
 */
class SplitElementWiseJobsIsomorphism : public IsomorphismType {
  /**
   * @brief List of job mapping names to match for splitting.
   *
   * Jobs with mappings in this list are candidates for splitting if their
   * tensor size exceeds hardware width (e.g., ["alu_add", "alu_mul"]).
   */
  std::vector<std::string> job_mappings_;

 public:
  /**
   * @brief Constructs the split element-wise jobs isomorphism.
   *
   * @param input_graph Pattern graph for matching (single vertex).
   * @param job_mappings List of job mapping names to match for splitting.
   */
  SplitElementWiseJobsIsomorphism(const BaseLayerJobGraphType& input_graph, const std::vector<std::string>& job_mappings)
      : IsomorphismType(input_graph), job_mappings_(job_mappings) {};

  /**
   * @brief Defines vertex matching criteria for this isomorphism.
   *
   * Matches vertices that are Job instances with mappings in the job_mappings_ list.
   * The pattern vertex (v1) is ignored; only the target vertex (v2) is checked.
   *
   * @return Vertex comparison function that checks job mapping membership.
   */
  VertexCompFunction vertex_comp_function() {
    return [this](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const VertexDescriptor, const VertexDescriptor v2) {
      auto job = std::dynamic_pointer_cast<Job>(G2[v2]);
      if (job == nullptr) {
        return false;
      }
      // Return true if job is mapped to a string in job_mappings_
      return std::ranges::any_of(job_mappings_, [&job](std::string_view job_mapping) { return job->mapping() == job_mapping; });
    };
  }

  /**
   * @brief Validates that the matched job requires splitting.
   *
   * Checks if the job's tensor size exceeds its hardware width, which would
   * require splitting the operation into multiple smaller jobs. Note that the
   * "hardware width" is currently defined as job->width(), because we set the
   * job's width to the Op width when we place the job. This is fragile and
   * should be changed.
   *
   * @param graph The graph containing the matched job.
   * @param isomorphism The discovered isomorphism mapping (single vertex).
   * @return true if tensor size exceeds width (splitting needed), false otherwise.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    auto job = std::dynamic_pointer_cast<Job>(graph[isomorphism.at(0)[0]]);
    int width = static_cast<int>(job->width());
    TensorSize tensor_size = job->tensorSizes(0);
    int tensor_size_prod = 1;
    for (auto dim_size : tensor_size) {
      tensor_size_prod = tensor_size_prod * static_cast<int>(dim_size);
    }
    if (width >= tensor_size_prod) {
      return false;
    }
    return true;
  }

  /**
   * @brief Constructs the transformed graph with split jobs, concat, and reshape.
   *
   * Creates a new graph where the original job is split into multiple smaller jobs
   * based on hardware width constraints. The split jobs are connected to a concat
   * operation, which feeds into a reshape operation to restore the original tensor shape.
   *
   * The splitting algorithm:
   * 1. Calculates n_splits = ceil(tensor_size / width)
   * 2. Divides tensor evenly: base_split_len = ceil(tensor_size / n_splits)
   * 3. Last split may have different size to handle remainder
   * 4. First job reuses original vertex (for edge reconnection)
   * 5. Remaining jobs are clones of the original
   *
   * @param input_graph The matched subgraph (single job vertex).
   * @param isomorphism The isomorphism mapping (unused in this implementation).
   * @return Transformed graph with split jobs, concat, and reshape operations.
   *
   * @note This function probably needs an aten::split function being added before each
   * split job. If someone uses this, add that.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    throw errors::Verify("Read the docstring. You probably need to fix this isomorphism.");
    BaseLayerJobGraphType ret_graph = input_graph;
    auto job = std::dynamic_pointer_cast<Job>(ret_graph[0]);
    int width = static_cast<int>(job->width());
    std::vector<SymDim> tensor_size = job->tensorSizes(0);
    int tensor_size_prod = 1;
    for (auto dim_size : tensor_size) {
      tensor_size_prod = tensor_size_prod * static_cast<int>(dim_size);
    }

    auto n_splits = (int)ceil((double)(tensor_size_prod) / (double)width);           // Number of jobs required
    auto base_split_len = (int)ceil((double)(tensor_size_prod) / (double)n_splits);  // Divide size evenly among jobs
    int final_split_len = base_split_len;
    if (tensor_size_prod % base_split_len != 0)
      final_split_len = tensor_size_prod - (n_splits - 1) * base_split_len;  // Last job holds leftover size

    int current_offset = 0;
    int offset = -1;
    std::vector<VertexDescriptor> vertices_to_concat;
    for (int i = 0; i < n_splits; ++i) {
      if (i < (n_splits - 1)) {
        offset = base_split_len;
      } else {
        offset = final_split_len;
      }
      if (i == 0) {
        // Do not clone the original vertex - instead, modify its attributes so that external edges can be reconnected.
        job->tensorSizes({{offset}});
        vertices_to_concat.push_back(0);
      } else {
        // Clone and connect the original vertex.
        auto cloned_job = std::dynamic_pointer_cast<Job>(std::dynamic_pointer_cast<VirtualNode>(ret_graph[0])->clone());
        vertices_to_concat.push_back(boost::add_vertex(cloned_job, ret_graph));
      }
      current_offset += offset;
    }
    auto concat_layer = std::make_shared<VirtualNode>(
        -1, "aten::cat", "none", arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", true, py::int_(0)}}}),
        tensor_size_init({{tensor_size_prod}}));
    VertexDescriptor concat_vertex = boost::add_vertex(concat_layer, ret_graph);
    auto reshape_layer = std::make_shared<VirtualNode>(
        -1, "aten::reshape", "none",
        arg_init_list({{"self", {"Tensor", false, py::none()}}, {"shape", {"List[int]", true, py::cast(tensor_size)}}}),
        std::vector<std::vector<SymDim>>{tensor_size});
    VertexDescriptor reshape_vertex = boost::add_vertex(reshape_layer, ret_graph);
    int idx = 0;
    for (auto vertex_to_concat : vertices_to_concat) {
      boost::add_edge(vertex_to_concat, concat_vertex, std::make_shared<Dependency>(-1, std::format("tensors[{}]", idx)), ret_graph);
      idx++;
    }
    boost::add_edge(concat_vertex, reshape_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
    return ret_graph;
  }
};

namespace split_element_wise_jobs_register {
/**
 * @brief Factory function to create a SplitElementWiseJobsIsomorphism instance.
 *
 * Creates the pattern graph (single vertex) and instantiates the isomorphism
 * with the specified job mappings. The pattern graph is used to match single
 * job vertices in the target graph.
 *
 * @param job_mappings List of job mapping names to match for splitting
 *                     (e.g., ["alu_add", "alu_mul"]).
 * @return Shared pointer to the configured isomorphism instance.
 *
 * @par Example
 * @code
 * auto iso = split_element_wise_jobs_isomorphism({"alu_add", "alu_mul"});
 * apply_isomorphism(graph, iso);
 * @endcode
 */
std::shared_ptr<SplitElementWiseJobsIsomorphism> split_element_wise_jobs_isomorphism(const std::vector<std::string>& job_mappings) {
  BaseLayerJobGraphType input_graph;
  auto job0 = std::make_shared<ghl::BaseNode>(0);
  boost::add_vertex(job0, input_graph);
  return std::make_shared<SplitElementWiseJobsIsomorphism>(input_graph, job_mappings);
}

/**
 * @brief Isomorphism factory function for Python binding registration.
 *
 * This lambda extracts the "job_mappings" parameter from Python kwargs and
 * creates a SplitElementWiseJobsIsomorphism instance. Used by the
 * REGISTER_ISOMORPHISM macro to enable dynamic lookup by name.
 *
 * @par Python Usage
 * @code{.py}
 * apply_isomorphism(
 *     layer_job_graph,
 *     "split_element_wise_jobs",
 *     job_mappings=["alu_add", "alu_mul"]
 * )
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return split_element_wise_jobs_isomorphism(kwargs["job_mappings"].cast<std::vector<std::string>>());
};

/**
 * @brief Registers the split_element_wise_jobs isomorphism in the global registry.
 *
 * This macro invocation registers the isomorphism under the name
 * "split_element_wise_jobs", making it available for dynamic lookup via
 * get_isomorphism() and apply_isomorphism().
 *
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */
REGISTER_ISOMORPHISM("split_element_wise_jobs")
}  // namespace split_element_wise_jobs_register