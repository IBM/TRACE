/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file vertex_comp_functions.h
 * @brief Common vertex comparison functions for graph isomorphism matching.
 *
 * This file provides a library of reusable vertex comparison functions that
 * can be used in isomorphism implementations to define matching criteria.
 * These functions are typically combined using logical operators to create
 * complex matching rules.
 *
 * All functions return VertexCompFunction objects that can be used in the
 * vertex_comp_function() method of Isomorphism classes.
 *
 * @see vertex_comp_functions.cpp
 * @see external/graph-hook-library/include/ghl/isomorphism/graph_isomorphisms.h
 */

#ifndef VERTEX_COMP_FUNCTIONS_H
#define VERTEX_COMP_FUNCTIONS_H

#include "../../../layer_job_graph_types.h"

/**
 * @brief Checks if a vertex is an unlocked VirtualNode.
 *
 * Returns a comparison function that matches vertices that are VirtualNode
 * instances and are unlocked (can be transformed). The returned lambda checks
 * if the target vertex (v2) can be dynamically cast to VirtualNode and is
 * unlocked. Unlocked nodes are eligible for transformation, while locked nodes
 * have been marked to prevent further modifications.
 *
 * @return Vertex comparison function that checks for unlocked VirtualNode.
 *
 * @note Only checks the target graph (G2) vertex; pattern graph (G1) vertex is ignored.
 *
 * @par Example
 * @code
 * VertexCompFunction vertex_comp_function() {
 *   return is_base_layer();
 * }
 * @endcode
 */
IsomorphismType::VertexCompFunction is_base_layer();

/**
 * @brief Checks if a vertex is of a specific type.
 *
 * Returns a comparison function that matches vertices that can be dynamically
 * cast to the specified type T. The returned lambda attempts to dynamically
 * cast the target vertex (v2) to type T, enabling type-based filtering of
 * vertices during isomorphism discovery.
 *
 * @tparam T The vertex type to match (e.g., Job, VirtualNode, TransferJob).
 * @return Vertex comparison function that checks vertex type.
 *
 * @note Only checks the target graph (G2) vertex; pattern graph (G1) vertex is ignored.
 *
 * @par Supported Types
 * The template needs to be explictly instantiated for types that may be targeted.
 * Currently template instantiations are provided for:
 * - ghl::BaseNode
 * - VirtualNode
 * - GlobalIOLayer
 * - Job
 * - TransferJob
 */
template <typename T>
IsomorphismType::VertexCompFunction is_vertex_type();

/**
 * @brief Checks if vertices have matching operation names.
 *
 * Returns a comparison function that matches vertices with the same operation
 * name (e.g., "aten::add", "trace_ops::dense_layer"). The returned lambda
 * compares the operation names of two VirtualNode vertices. Supports wildcard
 * matching: if the pattern vertex has operation name "*", it matches any
 * target operation.
 *
 * @return Vertex comparison function that checks operation name equality.
 *
 * @note Both vertices must be VirtualNode or inherited instances and the
 * target must be unlocked.
 * @note Wildcard "*" in pattern vertex matches any target operation name.
 */
IsomorphismType::VertexCompFunction matched_op_name();

/**
 * @brief Checks if vertices have matching job mapping names.
 *
 * Returns a comparison function that matches vertices with the same job
 * mapping (hardware flavor assignment). The returned lambda compares the
 * job mapping names of two VirtualNode vertices. Supports wildcard matching:
 * if the pattern vertex has mapping "*", it matches any target mapping.
 *
 * @return Vertex comparison function that checks mapping equality.
 *
 * @note Both vertices must be VirtualNode or inherited instances and the
 * target must be unlocked.
 * @note Wildcard "*" in pattern vertex matches any target mapping.
 */
IsomorphismType::VertexCompFunction matched_job_mapping();

/**
 * @brief Checks if a vertex has exactly one incoming edge.
 *
 * Returns a comparison function that matches vertices with in-degree of 1.
 * The returned lambda checks if the target vertex (v2) has exactly one
 * incoming edge. This is commonly used to ensure safe transformations that
 * assume a single input source, simplifying edge reconnection logic.
 *
 * @return Vertex comparison function that checks in-degree == 1.
 *
 * @note Only checks the target graph (G2) vertex; pattern graph (G1) vertex is ignored.
 */
IsomorphismType::VertexCompFunction single_input_edge();

/**
 * @brief Checks if a vertex has exactly one outgoing edge.
 *
 * Returns a comparison function that matches vertices with out-degree of 1.
 * The returned lambda checks if the target vertex (v2) has exactly one
 * outgoing edge. This is commonly used to ensure safe transformations that
 * assume a single output destination, simplifying edge reconnection logic.
 *
 * @return Vertex comparison function that checks out-degree == 1.
 *
 * @note Only checks the target graph (G2) vertex; pattern graph (G1) vertex is ignored.
 */
IsomorphismType::VertexCompFunction single_output_edge();

/**
 * @brief Checks if vertices have matching tensor sizes.
 *
 * Returns a comparison function that matches vertices with identical tensor
 * dimensions. The returned lambda compares the tensor sizes of two Job
 * vertices element-wise.
 *
 * @return Vertex comparison function that checks tensor size equality.
 *
 * @note Both vertices must be Job instances and the target must be unlocked.
 * @note Tensor sizes must match exactly (element-wise comparison).
 *
 * @par Example
 * @code
 * VertexCompFunction vertex_comp_function() {
 *   return matched_op_name() && matched_tensor_size();
 * }
 * @endcode
 */
IsomorphismType::VertexCompFunction matched_tensor_size();

#endif