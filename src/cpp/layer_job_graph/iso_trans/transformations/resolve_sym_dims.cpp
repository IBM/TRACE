/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file resolve_sym_dims.cpp
 * @brief Transformation for concretizing symbolic dimensions using their hint values.
 *
 * This file implements the resolve_sym_dims transformation, which resolves specified
 * symbolic dimensions to concrete values using their stored hint values (via SymDim::resolve(true)).
 *
 * The transformation is useful when symbolic dimensions have known hint values that
 * should be used to concretize the graph for a specific execution configuration.
 *
 * @see split_sym_dim.cpp
 * @see SymDim::resolve()
 * @see register_transformation.h
 */

#include "../../../layers/argument.h"
#include "../../../utils/errors.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

namespace b = boost;

/**
 * @brief Transformation that concretizes symbolic dimensions using their hint values.
 *
 * This transformation iterates through all vertices in the job graph and concretizes
 * specified symbolic dimensions by calling SymDim::resolve(true), which uses the hint
 * value stored in each SymDim instance. It also removes input vertices that only
 * provide symbolic dimension values (identified by having no argument tags on their
 * output edges).
 *
 * The transformation operates in three phases:
 * 1. Identify and mark for removal remove input vertices that only provide
 * symbolic dimensions
 * 2. Concretize matching symbolic dimensions in all tensor sizes using hints
 * 3. Concretize matching symbolic dimensions in all input arguments using hints
 *
 * @param kwargs Python keyword arguments containing:
 *               - `layer_job_graph`: The LayerJobGraph to transform (required)
 *               - `sym_dims`: Set of symbolic dimension names to resolve (required)
 *
 * @par Example Usage (from Python)
 * @code{.py}
 * # Assuming SymDims were created with hints, e.g., SymDim("batch_size", 32)
 * traceb.apply_transformation(
 *     graph,
 *     "resolve_sym_dims",
 *     sym_dims={"batch_size", "seq_len"}
 * )
 * # After transformation, "batch_size" becomes concrete value 32 (from hint)
 * @endcode
 *
 * @par Resolution Mechanism
 * For each symbolic dimension in the provided set, the transformation calls
 * SymDim::resolve(true), which:
 * - Uses the hint value provided when the SymDim was constructed
 * - Marks the dimension as concrete with that hint value
 * - Caches the symbol→value mapping in SymDim's global resolution map
 * - Throws errors::Runtime if the hint conflicts with an already-cached value
 *
 * This affects:
 * - **Tensor sizes**: All SymDim instances in tensor shapes
 * - **Input arguments**: SymDim and List[SymDim] argument constant values
 * - **Input vertices**: Removes vertices that only provided symbolic dimension values
 *
 * @par Difference from split_sym_dim
 * - **resolve_sym_dims**: Concretizes dimensions using hints, no graph replication
 * - **split_sym_dim**: Replicates graph nodes to process each batch element separately
 *
 * @par Hint Requirements
 * This transformation requires that all matching SymDim instances were constructed
 * with hint values (e.g., `SymDim("batch_size", 32)`). If a SymDim has no hint
 * (hint=-1), calling resolve(true) will use -1 as the concrete value, which may
 * cause issues downstream.
 *
 * @note The transformation uses fuzzy matching (substring search) to find
 *       symbolic dimensions, so "s0" will match "s0", "s0*2", "(s0) // 4", etc. The
 *       hint (set by pytorch at least) will account for the arithmetic already in the
 *       hint value.
 *
 * @throws errors::Verify If an input vertex has more than one dynamic dimension.
 * @throws errors::Runtime If a hint value conflicts with an already-cached symbol value.
 *
 * @see SymDim::resolve()
 * @see split_sym_dim
 */
transformationFunctionSignature resolve_sym_dims = [](const py::kwargs& kwargs) {
  LayerJobGraph& graph = kwargs["layer_job_graph"].cast<LayerJobGraph&>();
  std::set<std::string> sym_dims = kwargs["sym_dims"].cast<std::set<std::string>>();
  std::vector<LayerJobGraph::VertexDescriptor> vertices_to_delete;
  std::vector<LayerJobGraph::EdgeDescriptor> edges_to_delete;

  // Process all vertices
  for (auto v : b::make_iterator_range(b::vertices(graph.graph()))) {
    auto layer = std::dynamic_pointer_cast<VirtualNode>(graph[v]);

    // Handle input vertices (no incoming edges) that provide symbolic dimensions
    if (b::in_degree(v, graph.graph()) == 0) {
      if (layer->dynamicDims().size() > 1)
        throw errors::Verify("In what instance does an input have more than one dynamic dim?");
      for (const SymDim& dim : layer->dynamicDims()) {
        if (sym_dims.find(dim.symInt()) != sym_dims.end()) {
          // Mark edges without argument tags for deletion (these only pass symbolic dimensions)
          for (auto e : b::make_iterator_range(b::out_edges(v, graph.graph()))) {
            auto edge = std::static_pointer_cast<Dependency>(graph[e]);
            // Should have a better way to indicate that this edge is passing a symbolic dimension
            if (edge->argumentTag() == "")
              edges_to_delete.push_back(e);
          }

          // Remove edges
          for (auto e : edges_to_delete)
            b::remove_edge(e.m_source, e.m_target, graph.graph());

          // Mark vertex for deletion if it has no remaining outgoing edges
          if (b::out_degree(v, graph.graph()) == 0)
            vertices_to_delete.push_back(v);
        }
      }
    }

    // Resolve symbolic dimensions in tensor sizes
    for (TensorSize& tensor_size : layer->tensorSizes())
      for (SymDim& dim : tensor_size)
        for (const std::string& trg_dim : sym_dims)
          if (dim.symInt().find(trg_dim) != std::string::npos)
            dim.resolve(true);

    // Resolve symbolic dimensions in input arguments
    for (const auto& [name, const_arg] : layer->inputArguments()) {
      argument& arg = layer->inputArgument(name);  // Get non-const argument

      // Resolve dimensions in argument shape
      for (SymDim& dim : arg.shape())
        for (const std::string& trg_dim : sym_dims)
          if (dim.symInt().find(trg_dim) != std::string::npos)
            dim.resolve(true);

      // Handle SymDim constant values
      if (arg.type() == "SymDim") {
        auto constant_value = py::cast<SymDim>(arg.constantValue());
        for (const std::string& trg_dim : sym_dims)
          if (constant_value.symInt().find(trg_dim) != std::string::npos) {
            constant_value.resolve(true);
            arg.constantValue(py::cast(constant_value));
          }
      }
      // Handle List[SymDim] constant values
      else if (arg.type() == "List[SymDim]") {
        auto constant_value = py::cast<std::vector<SymDim>>(arg.constantValue());
        for (SymDim& dim : constant_value)
          for (const std::string& trg_dim : sym_dims)
            if (dim.symInt().find(trg_dim) != std::string::npos)
              dim.resolve(true);
        arg.constantValue(py::cast(constant_value));
      }
    }
  }

  // Clean up: Remove vertices that only provided symbolic dimensions
  for (auto v : vertices_to_delete) {
    b::clear_out_edges(v, graph.graph());
    b::remove_vertex(v, graph.graph());
  }
};

namespace {
REGISTER_TRANSFORMATION("resolve_sym_dims", resolve_sym_dims)
}  // namespace
