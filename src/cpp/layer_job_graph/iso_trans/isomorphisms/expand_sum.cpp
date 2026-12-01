/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file expand_sum.cpp
 * @brief Isomorphism for expanding sum operations into linear chains of additions.
 *
 * This file implements an isomorphism that expands aten::sum operations (which
 * reduce along the nth dimension) into explicit linear chains of slice and add
 * operations. This transformation is essential for hardware architectures with
 * single accumulation units, enabling efficient streaming accumulation where
 * individual elements are sliced and accumulated sequentially.
 *
 * The transformation pattern:
 * - Input: sum(tensor[N, M], dim=0) → result[1, M]
 * - Output: Linear chain of N slices followed by N-1 adds
 *
 * For a tensor with shape [N, M], the transformation creates:
 * 1. N slice operations extracting each row: tensor[i:i+1, :]
 * 2. N-1 add operations accumulating slices sequentially
 *
 *
 * @note The isomorphism also handles optional unsqueeze operations following sum operations.
 * (Why are we doing this?)
 * @note Assumes reduction along first dimension. Can be generalized if needed.
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 * @see accumulation_tree.cpp
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../utils/errors.h"
#include "../../edge.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class ExpandSumIsomorphism
 * @brief Isomorphism that expands sum operations into linear accumulation chains.
 *
 * This isomorphism identifies aten::sum operations and expands them into explicit
 * sequences of slice and add operations. The linear structure is optimal for
 * hardware with a single accumulation unit, as it allows streaming individual rows
 * into the accumulator one at a time.
 *
 * The transformation process:
 * 1. Discovers sum operations (with preceding operation)
 * 2. Optionally extends the pattern to include following aten::unsqueeze operations
 * 3. Determines tensor dimensions from the input
 * 4. Constructs N slice operations (one per row)
 * 5. Constructs N-1 add operations forming a linear accumulation chain
 *
 * @par Example Transformation
 * For input tensor shape [3, 128]:
 *
 * Before (implicit sum):
 * @code
 * input[3, 128] ─→ sum(dim=0) ─→ result[1, 128]
 * @endcode
 *
 * After (explicit linear accumulation):
 * @code
 * input[3, 128] ─┬─→ slice[0:1] ─┬─→ add ─┬─→ add ─→ result[1, 128]
 *                ├─→ slice[1:2] ─┘        │
 *                └─→ slice[2:3] ──────────┘
 * @endcode
 *
 *
 * @note The pattern graph expects any operation followed by aten::sum.
 * @note Handles optional unsqueeze operations that may follow sum operations.
 * @note Expansion enables efficient streaming accumulation on constrained hardware.
 */
class ExpandSumIsomorphism : public IsomorphismType {

 public:
  /**
   * @brief Constructs an ExpandSumIsomorphism with the given pattern graph.
   *
   * @param input_graph The pattern graph defining the sum operation structure to match.
   */
  explicit ExpandSumIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  /**
   * @brief Defines vertex matching criteria for sum operations.
   *
   * Returns a comparison function that matches vertices based on operation name.
   * This isomorphism specifically looks for aten::sum operations (and their
   * preceding operations) to expand into linear accumulation chains.
   *
   * @return Vertex comparison function that checks operation name equality.
   *
   * @note Uses the matched_op_name() helper function for comparison.
   * @note The pattern graph includes a wildcard (*) for the preceding operation.
   */
  VertexCompFunction vertex_comp_function() { return matched_op_name(); }

  /**
   * @brief Specializes the isomorphism to include optional unsqueeze operations.
   *
   * Extends the initial isomorphism mapping to include any aten::unsqueeze
   * operations that immediately follow the sum operation. This allows the
   * transformation to handle patterns where the summed result is reshaped.
   *
   * The specialized mapping structure:
   * - Index 0: Operation preceding sum (wildcard matched)
   * - Index 1: Sum operation
   * - Index 2: Optional unsqueeze operation following sum (if present)
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The initial isomorphism mapping (contains sum operation).
   * @return Extended isomorphism mapping including unsqueeze if present.
   *
   * @throws errors::Verify If the sum operation has more than one output edge.
   *
   * @note Only extends the mapping if an unsqueeze operation is found.
   * @note Assumes sum operations typically have at most one output.
   */
  IsoMap specialize_isomorphism(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    IsoMap specialized_isomorphism = isomorphism;
    if (b::out_degree(specialized_isomorphism.at(1)[0], graph) > 1) {
      throw errors::Verify("In what situations is the output degree of aten::sum > 1?");
    }
    for (EdgeDescriptor edge : b::make_iterator_range(b::out_edges(specialized_isomorphism.at(1)[0], graph))) {
      auto trg = std::dynamic_pointer_cast<VirtualNode>(graph[b::target(edge, graph)]);
      if (trg->opName() == "aten::unsqueeze")
        specialized_isomorphism[2].push_back(b::target(edge, graph));
    }
    return specialized_isomorphism;
  }

  /**
   * @brief Constructs the transformed graph with explicit slice and add operations.
   *
   * Creates a new graph that expands the sum operation into:
   * 1. One clone of the input operation (vertex 0)
   * 2. N slice operations (one per row in first dimension)
   * 3. N-1 add operations forming a linear accumulation chain
   *
   * The graph structure enables sequential accumulation:
   * - Each slice extracts one row: tensor[i:i+1, :]
   * - Adds are chained: (slice0 + slice1) + slice2 + ...
   * - Each add accumulates one new row into the running result
   *
   * @param input_graph The matched subgraph to transform (contains sum operation).
   * @param isomorphism The isomorphism mapping (preserved, not modified).
   * @return The transformed graph with explicit slice and add operations.
   *
   * @note Determines number of slices from first dimension of input tensor.
   * @note Creates N-1 add operations for N input rows.
   * @note All slices extract single rows (shape [1, M] from [N, M]).
   * @note Vertex 0 is cloned from input; remaining vertices are newly created.
   * @note Graph structure: input → N slices → N-1 adds (linear chain).
   *
   * @par Graph Layout
   * Vertices are arranged as:
   * - Vertex 0: Input operation (cloned)
   * - Vertices 1 to N: Slice operations
   * - Vertices N+1 to 2N-1: Add operations
   *
   * @par Edge Pattern
   * - Input → all slices (fan-out)
   * - Slices → adds in pairs (linear accumulation)
   * - Add i uses: slice[2i] as "self", slice[2i+1] as "other"
   *
   * @warning [TODO] Line 48: Comment suggests this logic should be templated/modularized
   *          for other job types that can be implemented as trees.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType new_graph;
    auto tensor_size = std::dynamic_pointer_cast<VirtualNode>(input_graph[0])->tensorSizes(0);
    int num_inputs = static_cast<int>(tensor_size[0]);
    int num_adders = num_inputs - 1;
    int last_dim = static_cast<int>(tensor_size[1]);
    b::add_vertex(input_graph[0]->clone(), new_graph);
    for (int i = 0; i < num_inputs; i++) {
      auto slice_job = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                     arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                    {"dim", {"int", false, py::int_(0)}},
                                                                    {"start", {"int", false, py::int_(i)}},
                                                                    {"end", {"int", false, py::int_(i + 1)}}}),
                                                     tensor_size_init({{1, last_dim}}));
      VertexDescriptor slice_v = b::add_vertex(slice_job, new_graph);
      b::add_edge(0, slice_v, std::make_shared<Dependency>(-1, "self"), new_graph);
    }
    for (int i = 0; i < num_adders; i++) {
      // TODO: Template/modularize this logic for other job types that can be implemented as trees.
      auto add_job = std::make_shared<VirtualNode>(
          -1, "aten::add", "none",
          arg_init_list(
              {{"self", {"Tensor", false, py::none()}}, {"other", {"Tensor", false, py::none()}}, {"alpha", {"number", true, py::none()}}}),
          tensor_size_init({{1, last_dim}}));
      VertexDescriptor add_v = b::add_vertex(add_job, new_graph);
      b::add_edge(i * 2 + 1, add_v, std::make_shared<Dependency>(-1, "self"), new_graph);
      b::add_edge(i * 2 + 2, add_v, std::make_shared<Dependency>(-1, "other"), new_graph);
    }
    return new_graph;
  }
};

namespace expand_sum_register {
/**
 * @brief Factory function for creating ExpandSumIsomorphism instances.
 *
 * Creates a pattern graph representing a sum operation to be matched and
 * expanded. The pattern has two vertices:
 * 1. Wildcard operation (*) - matches any operation producing the input
 * We grab the input operation to make edge reconstruction easier.
 * 2. Sum operation (aten::sum) - the operation to be expanded
 *
 * Pattern structure (to be expanded):
 * @code
 * *(0) ─→ sum(1)
 * @endcode
 *
 * @return Shared pointer to a new ExpandSumIsomorphism instance.
 *
 * @note The wildcard (*) matches any operation, focusing on the sum to expand.
 * @note The transformation expands the sum into N slices and N-1 adds.
 * @note Vertex IDs in the pattern (0, 1) are used for mapping during transformation.
 */
std::shared_ptr<ExpandSumIsomorphism> expand_sum_isomorphism() {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<VirtualNode>(-1, "*");
  b::add_vertex(job, input_graph);
  job = std::make_shared<VirtualNode>(-1, "aten::sum");
  b::add_vertex(job, input_graph);
  b::add_edge(0, 1, input_graph);
  return std::make_shared<ExpandSumIsomorphism>(input_graph);
}

/**
 * @brief Isomorphism factory function for registration system.
 *
 * Lambda function that creates ExpandSumIsomorphism instances. This function
 * is registered in the global isomorphism map and can be retrieved by name
 * "expand_sum".
 *
 * @param kwargs Python keyword arguments (unused for this isomorphism).
 * @return Shared pointer to a new ExpandSumIsomorphism instance.
 *
 * @note The registration name is "expand_sum".
 * @note This transformation expands sum operations into linear accumulation chains
 *       for efficient execution on hardware with single accumulation units.
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return expand_sum_isomorphism();
};

REGISTER_ISOMORPHISM("expand_sum")
}  // namespace expand_sum_register
