/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file broadcast_concat.h
 * @brief Utilities for broadcasting and concatenating tensors in graph transformations.
 *
 * This file provides helper functions for splitting a single tensor source to multiple
 * target vertices (broadcast) and combining multiple tensor sources into a single target
 * (concatenation). These operations are commonly used in isomorphisms that split or merge
 * operations across multiple hardware units.
 *
 * @see broadcast_concat.cpp
 */

#ifndef BROADCAST_CONCAT_H
#define BROADCAST_CONCAT_H

#include "../../../layer_job_graph_types.h"

/** @brief Type alias for vertex descriptors in layer job graphs. */
using Vertex = LayerJobGraphType::VertexDescriptor;

/**
 * @brief Broadcasts a source tensor to multiple target vertices with slicing.
 *
 * This function takes a single source vertex and distributes its tensor data to multiple
 * target vertices by inserting appropriate slice operations. If the source tensor is too
 * small, it will be repeated (broadcast) to match the total size needed by all targets.
 * If the source tensor has multiple dimensions, it will be flattened first.
 *
 * @param source Source vertex containing the tensor to broadcast.
 * @param targets Vector of target vertices that will receive sliced portions of the source.
 * @param edge_names Vector of edge argument tags for connecting slices to targets (e.g., "self", "mat2").
 * @param graph Graph to modify (modified in place).
 *
 * @pre source must be a VirtualNode with valid tensor sizes.
 * @pre targets.size() must equal edge_names.size().
 * @pre All target vertices must have 1D tensor sizes (multi-dimensional support is TODO).
 * @pre If total target size > source size, source size must evenly divide total target size.
 *
 * @post New vertices are added to graph: flatten (if needed), repeat (if needed), and slice operations.
 * @post Edges are created connecting source → flatten → repeat → slices → targets.
 *
 * @par Transformation Process
 * 1. If source is multi-dimensional: Insert flatten operation to 1D
 * 2. Calculate total size needed by all targets
 * 3. If total size > source size: Insert repeat operation to broadcast
 * 4. For each target: Insert slice operation to extract appropriate portion
 * 5. Connect each slice to its corresponding target with the specified edge name
 *
 * @par Example
 * @code
 * // Broadcast a weight tensor [512] to 3 MM operations needing [200], [200], [112]
 * // Total needed: 512, source: 512 → no repeat needed, just slice
 * broadcast_to_vertices(weight_vertex, {mm1, mm2, mm3}, {"mat2", "mat2", "mat2"}, graph);
 * // Result: weight → slice[0:200] → mm1
 * //         weight → slice[200:400] → mm2
 * //         weight → slice[400:512] → mm3
 * @endcode
 *
 * @note Currently only supports 1D target tensors (see line 32 in .cpp).
 * @note This function has not been reviewed in detail.
 * @see split_wide_mm.cpp for usage example
 */
void broadcast_to_vertices(Vertex source, const std::vector<Vertex>& targets, const std::vector<std::string>& edge_names,
                           BaseLayerJobGraphType& graph);

/**
 * @brief Concatenates multiple source vertices into a single target vertex.
 *
 * This function combines tensors from multiple source vertices into a single target
 * vertex by inserting a concatenation operation.
 *
 * @param sources Vector of source vertices whose tensors will be concatenated.
 * @param target Target vertex that will receive the concatenated result.
 * @param graph Graph to modify (modified in place).
 *
 * @warning This function is not yet implemented (see line 68 in .cpp). This description
 * is a proposal for what the function should look like.
 *
 * @par Intended Behavior
 * When implemented, this function should:
 * 1. Create an aten::cat operation
 * 2. Connect all source vertices to the cat operation
 * 3. Connect the cat operation to the target vertex
 *
 * @note TODO: Implement this function.
 */
void concat_from_vertices(const std::vector<Vertex>& sources, Vertex target, BaseLayerJobGraphType& graph);

#endif