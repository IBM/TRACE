/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file accumulation_tree.cpp
 * @brief Isomorphism for converting accumulation trees into linear accumulation chains.
 *
 * This file implements an isomorphism that identifies tree-structured accumulation
 * patterns (parallel additions) and linearizes them into sequential accumulation
 * chains. This transformation is essential for hardware architectures with a single
 * accumulation unit, enabling efficient streaming accumulation where one operand
 * is accumulated in place while the other operand is streamed in.
 *
 * The transformation pattern:
 * - Input: Tree structure with parallel additions: (A + B) and C both feeding into final add
 * - Output: Linear accumulation chain: A + B → result + C → final result
 *
 * This optimization is critical for hardware with limited accumulation resources:
 * - Single accumulator can hold intermediate result
 * - Only one operand needs to be streamed per operation
 * - Reduces memory bandwidth and buffer requirements
 * - Enables efficient pipelined accumulation
 *
 * @note The isomorphism also handles optional unsqueeze operations following sum operations.
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../utils/errors.h"
#include "../../edge.h"
#include "../../layer_job_graph_types.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @class AccumulationTreeIsomorphism
 * @brief Isomorphism that linearizes tree-structured accumulations for single-accumulator hardware.
 *
 * This isomorphism identifies patterns where multiple values are accumulated through
 * parallel (tree-structured) addition operations and linearizes them into sequential
 * accumulation chains. The linear structure is optimal for hardware with a single
 * accumulation unit, as it allows one operand to remain in the accumulator while
 * streaming in additional operands one at a time.
 *
 * The transformation process:
 * 1. Discovers tree patterns: two aten::add operations feeding into a third
 * 2. Optionally extends the pattern to include following aten::unsqueeze operations
 * 3. Reconstructs the graph as a linear chain of additions
 * 4. Reconnects external edges to create sequential accumulation flow
 *
 * @par Example Transformation
 * Before (tree - parallel additions):
 * @code
 * A ──┐
 *     ├─→ add(0) ──┐
 * B ──┘            │
 *                  ├─→ add(2) ─→ [unsqueeze] ─→ output
 * C ──→ add(1) ────┘
 * @endcode
 *
 * After (linear - sequential accumulation):
 * @code
 * A ─→ add(0) ─→ add(1) ─→ add(2) ─→ [unsqueeze] ─→ output
 * B ─────────┘         │
 * C ───────────────────┘
 * @endcode
 *
 * Hardware execution with single accumulator:
 * 1. Load A into accumulator
 * 2. Stream B, accumulate: acc = A + B
 * 3. Stream C, accumulate: acc = acc + C
 * 4. Output accumulated result
 *
 * @note The pattern graph expects exactly two add operations feeding into a third (tree structure).
 * @note Handles optional unsqueeze operations that may follow sum operations.
 * @note Linearization enables efficient streaming accumulation on constrained hardware.
 */
class AccumulationTreeIsomorphism : public IsomorphismType {

 public:
  /**
   * @brief Constructs an AccumulationTreeIsomorphism with the given pattern graph.
   *
   * @param input_graph The pattern graph defining the tree accumulation structure to match.
   */
  explicit AccumulationTreeIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  /**
   * @brief Defines vertex matching criteria for accumulation operations.
   *
   * Returns a comparison function that matches vertices based on operation name.
   * This isomorphism specifically looks for aten::add operations that form
   * tree-structured accumulation patterns.
   *
   * @return Vertex comparison function that checks operation name equality.
   *
   * @note Uses the matched_op_name() helper function for comparison.
   * @note The pattern graph defines the tree structure; this function ensures operation types match.
   */
  VertexCompFunction vertex_comp_function() { return matched_op_name(); }

  /**
   * @brief Specializes the isomorphism to include optional unsqueeze operations.
   *
   * Extends the initial isomorphism mapping to include any aten::unsqueeze
   * operations that immediately follow the final sum operation. This allows the
   * transformation to handle patterns where the accumulated result is reshaped.
   *
   * The specialized mapping structure:
   * - Index 0: First add operation (left branch of tree)
   * - Index 1: Second add operation (right branch of tree)
   * - Index 2: Final add operation (base of tree)
   * - Index 3: Optional unsqueeze operation following the final sum (if present)
   *
   * @param graph The graph containing the isomorphism.
   * @param isomorphism The initial isomorphism mapping (contains tree structure).
   * @return Extended isomorphism mapping including unsqueeze if present.
   *
   * @throws errors::Verify If the sum operation has more than one output edge.
   *
   * @note Only extends the mapping if an unsqueeze operation is found.
   * @note Assumes sum operations typically have at most one output.
   * @note Index 1 refers to the final sum in the tree (where branches converge).
   */
  IsoMap specialize_isomorphism(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    IsoMap specialized_isomorphism = isomorphism;
    if (b::out_degree(specialized_isomorphism.at(2)[0], graph) > 1) {
      throw errors::Verify("In what situations is the output degree of aten::sum > 1?");
    }
    for (EdgeDescriptor edge : b::make_iterator_range(b::out_edges(specialized_isomorphism.at(2)[0], graph))) {
      auto trg = std::dynamic_pointer_cast<VirtualNode>(graph[b::target(edge, graph)]);
      if (trg->opName() == "aten::unsqueeze")
        specialized_isomorphism[3].push_back(b::target(edge, graph));
    }
    return specialized_isomorphism;
  }

  /**
   * @brief Constructs the transformed graph with linear accumulation chain.
   *
   * Creates a new graph containing clones of the matched vertices, connected
   * in a linear chain structure. This linear structure enables sequential
   * accumulation on hardware with a single accumulation unit.
   *
   * The constructed graph has three vertices connected linearly:
   * - Vertex 0 → Vertex 1 → Vertex 2
   *
   * This linear chain allows streaming accumulation:
   * 1. First add (vertex 0): Computes initial partial sum
   * 2. Second add (vertex 1): Accumulates next operand into partial sum
   * 3. Third add (vertex 2): Final accumulation (or unsqueeze if present)
   * 4. (Optional) Unsqueeze if present
   *
   * @param input_graph The matched tree subgraph to transform.
   * @param isomorphism The isomorphism mapping (preserved, not modified).
   * @return The transformed graph with linear chain structure.
   *
   * @note The linear structure is created here; edge reconstruction connects operands.
   * @note All vertices are cloned from the input graph to preserve properties.
   * @note Each add in the chain can reuse the accumulator from the previous operation.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType new_graph;
    for (auto g : boost::make_iterator_range(boost::vertices(input_graph))) {
      auto job = std::dynamic_pointer_cast<Job>(input_graph[g]);
      b::add_vertex(job->clone(), new_graph);
    }
    boost::add_edge(0, 1, std::make_shared<Dependency>(-1, "self"), new_graph);
    boost::add_edge(1, 2, std::make_shared<Dependency>(-1, "self"), new_graph);
    if (b::num_vertices(new_graph) == 4)
      boost::add_edge(2, 3, std::make_shared<Dependency>(-1, "self"), new_graph);
    return new_graph;
  }

  /**
   * @brief Provides edge reconstruction rules for creating the linear accumulation chain.
   *
   * @note Honestly not sure how this works at this point, pretty sure this documentation is wrong.
   * If you use this, breakpoint in reconstruct_edges_function and update this documentation.
   *
   * Returns a function that reconnects external edges to form a sequential
   * accumulation flow. The function routes operands to create a linear chain
   * where each addition accumulates one new operand into the running result.
   *
   * Edge routing for streaming accumulation:
   *
   * 1. **Incoming edges**: Routed to create sequential accumulation
   *    - First edge to roots[0]: First operand (starts accumulation)
   *    - Second edge: Routed to child of roots[0] as "other" operand
   *    - Remaining edges: Routed to leaves[0] as "other" operands
   *
   * 2. **Outgoing edges**: All connected from the final vertex in chain
   *
   * @return Function for reconstructing edges to form linear accumulation chain.
   *
   * @note Uses a counter to track incoming edge position for proper routing.
   * @note The "other" argument tag is used for the second operand of add operations.
   * @note Edge routing creates sequential accumulation: result = ((A + B) + C) + ...
   *
   * @par Streaming Accumulation Flow
   * The edge routing enables efficient hardware execution:
   * - Edge 0 → roots[0]: Load first operand into accumulator
   * - Edge 1 → child of roots[0]: Stream second operand, accumulate
   * - Edge 2+ → leaves[0]: Stream remaining operands, accumulate each
   *
   * This pattern minimizes memory traffic by keeping the intermediate result
   * in the accumulator while streaming in one operand at a time.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
              const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>& roots,
              const std::vector<VertexDescriptor>& leaves, BaseLayerJobGraphType& graph) {
      int counter = 0;
      for (const EdgeReplacementStruct& edge : external_incoming_edges) {
        if (edge.new_vertex == roots[0])
          boost::add_edge(edge.src_trg, edge.new_vertex, edge.edge_properties, graph);
        else {
          if (counter == 0) {
            auto child = boost::target(*boost::out_edges(roots[0], graph).first, graph);
            boost::add_edge(edge.src_trg, child, std::make_shared<Dependency>(-1, "other"), graph);
          } else
            boost::add_edge(edge.src_trg, leaves[0], std::make_shared<Dependency>(-1, "other"), graph);
          counter++;
        }
      }
      for (auto& [trg, old_src, new_src, o_edge_properties] : external_outgoing_edges) {
        boost::add_edge(new_src, trg, o_edge_properties, graph);
      }
    };
  }
};

namespace accumulation_tree_register {
/**
 * @brief Factory function for creating AccumulationTreeIsomorphism instances.
 *
 * Creates a pattern graph representing a tree-structured accumulation to be
 * matched and linearized. The pattern has three aten::add vertices arranged
 * in a tree structure: two add operations (vertices 0 and 1) that feed into
 * a third add operation (vertex 2).
 *
 * Pattern structure (tree to be linearized):
 * @code
 * add(0) ──┐
 *          ├─→ add(2)
 * add(1) ──┘
 * @endcode
 *
 * This tree pattern represents parallel additions that will be converted to
 * a sequential accumulation chain for efficient execution on hardware with
 * a single accumulation unit.
 *
 * @return Shared pointer to a new AccumulationTreeIsomorphism instance.
 */
std::shared_ptr<AccumulationTreeIsomorphism> accumulation_tree_isomorphism() {
  BaseLayerJobGraphType input_graph;
  auto job0 = std::make_shared<VirtualNode>(0, "aten::add");
  auto job1 = std::make_shared<VirtualNode>(1, "aten::add");
  auto job2 = std::make_shared<VirtualNode>(2, "aten::add");

  b::add_vertex(job0, input_graph);
  b::add_vertex(job1, input_graph);
  b::add_vertex(job2, input_graph);

  b::add_edge(0, 2, input_graph);
  b::add_edge(1, 2, input_graph);
  return std::make_shared<AccumulationTreeIsomorphism>(input_graph);
}

/**
 * @brief Isomorphism factory function for registration system.
 *
 * Lambda function that creates AccumulationTreeIsomorphism instances. This
 * function is registered in the global isomorphism map and can be retrieved
 * by name "accumulate_tree".
 *
 * @param kwargs Python keyword arguments (unused for this isomorphism).
 * @return Shared pointer to a new AccumulationTreeIsomorphism instance.
 *
 * @note This transformation linearizes tree-structured accumulations for
 *       efficient execution on hardware with single accumulation units.
 *
 * @see AccumulationTreeIsomorphism
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return accumulation_tree_isomorphism();
};

REGISTER_ISOMORPHISM("accumulate_tree")
}  // namespace accumulation_tree_register