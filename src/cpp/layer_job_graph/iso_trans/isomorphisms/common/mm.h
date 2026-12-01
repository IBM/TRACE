/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file mm.h
 * @brief Common utilities for matrix multiplication isomorphisms.
 *
 * This file provides shared functionality for isomorphisms that transform
 * matrix multiplication operations, including pattern graph construction,
 * vertex identification, size checking, and edge reconstruction.
 *
 * These utilities are used by various MM-related isomorphisms such as
 * split_tall_mm, split_wide_mm, and other transformations that need to
 * identify and manipulate matrix multiplication subgraphs.
 *
 * @see split_tall_mm.cpp
 * @see split_wide_mm.cpp
 */

#ifndef MM_H
#define MM_H

#include "../../../layer_job_graph_types.h"

/** @brief Type alias for vertex descriptors in layer job graphs. */
using Vertex = LayerJobGraphType::VertexDescriptor;

class VirtualNode;

/**
 * @struct mmVertices
 * @brief Container for vertices that comprise a matrix multiplication subgraph.
 *
 * This structure holds vertex descriptors for all components of an MM operation,
 * including the core MM operation, its inputs, optional bias, and optional
 * activation function. Vertices are initialized to ULONG_MAX to indicate
 * "not found" or "not present".
 *
 * @par Typical MM Subgraph Structure
 * - input_vertex: Source of input activations
 * - weight_vertex: Source of weight matrix
 * - mm_vertex: The matrix multiplication operation
 * - bias_vertex: Optional bias addition (if present)
 * - bias_io_vertex: Optional bias input source (if present)
 * - activation_vertex: Optional activation function (e.g., ReLU) applied after MM
 *
 * @note ULONG_MAX indicates the vertex was not found or is not applicable.
 */
struct mmVertices {
  /** @brief Vertex descriptor for the matrix multiplication operation. */
  Vertex mm_vertex = ULONG_MAX;

  /** @brief Vertex descriptor for the input activation tensor source. */
  Vertex input_vertex = ULONG_MAX;

  /** @brief Vertex descriptor for the weight matrix source. */
  Vertex weight_vertex = ULONG_MAX;

  /** @brief Vertex descriptor for the bias addition operation (if present). */
  Vertex bias_vertex = ULONG_MAX;

  /** @brief Vertex descriptor for the bias tensor source (if present). */
  Vertex bias_io_vertex = ULONG_MAX;

  /** @brief Vertex descriptor for the activation function (if present). */
  Vertex activation_vertex = ULONG_MAX;
};

/**
 * @enum tw
 * @brief Dimension specification for matrix size checking.
 *
 * Specifies whether to check the height (TALL) or width (WIDE) dimension
 * of a matrix operation against a size constraint.
 */
enum class tw {
  TALL,  ///< Check height dimension (number of rows).
  WIDE   ///< Check width dimension (number of columns).
};

/**
 * @brief Constructs a pattern graph for matching matrix multiplication operations.
 *
 * Creates a small graph representing the structure of an MM operation, which
 * can be used as a pattern for isomorphism discovery. The pattern includes
 * the MM operation and its input/weight sources.
 *
 * @param mm_layer_type Operation name to match (default "*" matches any MM type).
 *                      Common values: "trace_ops::dense_layer", "aten::mm", "*"
 * @return Pattern graph for MM operation matching.
 *
 * @par Example
 * @code
 * // Create pattern for any MM operation
 * auto pattern = mm_graph();
 *
 * // Create pattern for specific dense_layer operations
 * auto dense_pattern = mm_graph("trace_ops::dense_layer");
 * @endcode
 *
 * @note The wildcard "*" allows matching any MM-like operation.
 * @see split_tall_mm.cpp for usage example
 */
BaseLayerJobGraphType mm_graph(std::string mm_layer_type = "*");

/**
 * @brief Identifies all vertices in a matrix multiplication subgraph.
 *
 * Analyzes a graph to locate and return descriptors for all components of
 * an MM operation, including the MM itself, inputs, optional bias, and
 * optional activation function.
 *
 * @param graph Graph to analyze (typically from apply_isomorphism_to_graph).
 * @param strict If true, requires exact pattern matching; if false, allows
 *               more flexible matching with optional components.
 * @return mmVertices struct containing vertex descriptors for all identified components.
 *
 * @par Identification Process
 * 1. Locates the MM operation vertex
 * 2. Identifies input and weight source vertices
 * 3. Checks for optional bias addition
 * 4. Checks for optional activation function
 * 5. Returns all found vertices in mmVertices struct
 *
 * @par Example
 * @code
 * auto vertices = identify_mm_vertices(graph, true);
 * auto mm_node = graph[vertices.mm_vertex];
 * auto input_node = graph[vertices.input_vertex];
 * @endcode
 *
 * @note Vertices not found in the graph will have value ULONG_MAX.
 * @see mmVertices
 * @see split_tall_mm.cpp for usage example
 */
mmVertices identify_mm_vertices(const BaseLayerJobGraphType& graph, bool strict = false);

/**
 * @brief Checks if a vertex represents a constant bias addition.
 *
 * Determines whether the given vertex is an addition operation where one
 * operand is a constant (bias term). This is used to identify bias additions
 * in MM+bias patterns.
 *
 * @param v Vertex to check.
 * @param graph Graph containing the vertex.
 * @return Vertex descriptor of the constant operand if v is a constant add,
 *         otherwise returns an invalid vertex descriptor.
 *
 * @note A constant add is typically an aten::add operation where one input
 *       is a GlobalIOLayer or other constant source.
 */
Vertex check_if_constant_add(Vertex v, const BaseLayerJobGraphType& graph);

/**
 * @brief Checks if a vertex represents an activation function.
 *
 * Determines whether the given vertex is an activation function operation
 * such as ReLU, sigmoid, tanh, etc. This is used to identify activation
 * functions that follow MM operations.
 *
 * @param v Vertex to check.
 * @param graph Graph containing the vertex.
 * @return true if v is an activation function, false otherwise.
 *
 * @par Recognized Activations
 * Current recognized activation functions are: aten::gelu, aten::relu, and aten::silu.
 * Feel free to add more.
 */
bool check_if_activation(Vertex v, const BaseLayerJobGraphType& graph);

/**
 * @brief Checks if an MM operation exceeds a size constraint.
 *
 * Examines the dimensions of a matrix multiplication operation to determine
 * if it exceeds a specified maximum value in either the height (TALL) or
 * width (WIDE) dimension.
 *
 * @param graph Graph containing the MM operation (typically from apply_isomorphism_to_graph).
 * @param max_val Maximum allowed size for the specified dimension.
 * @param tall_or_wide Which dimension to check (tw::TALL for height, tw::WIDE for width).
 * @return true if the operation exceeds max_val in the specified dimension.
 *
 * @par Example
 * @code
 * // Check if MM operation is taller than 512
 * if (check_if_oversize(graph, 512, tw::TALL)) {
 *   // Apply split_tall_mm transformation
 * }
 * @endcode
 *
 * @note This function is typically used in is_isomorphism_valid() to determine
 *       whether a transformation should be applied.
 * @see SplitTallMMIsomorphism::is_isomorphism_valid()
 */
bool check_if_oversize(const BaseLayerJobGraphType& graph, int max_val, tw tall_or_wide);

#endif