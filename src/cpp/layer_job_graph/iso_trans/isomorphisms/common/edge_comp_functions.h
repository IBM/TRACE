/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file edge_comp_functions.h
 * @brief Common edge comparison functions for graph isomorphism matching.
 *
 * This file provides a library of reusable edge comparison functions that
 * can be used in isomorphism implementations to define edge matching criteria.
 * These functions are used in the edge_comp_function() method of Isomorphism
 * classes to control which edges are considered equivalent during pattern
 * matching.
 *
 * All functions return EdgeCompFunction objects that compare edges between
 * the pattern graph and target graph during isomorphism discovery.
 *
 * @see edge_comp_functions.cpp
 * @see vertex_comp_functions.h
 * @see external/graph-hook-library/include/ghl/isomorphism/graph_isomorphisms.h
 */

#ifndef EDGE_COMP_FUNCTIONS_H
#define EDGE_COMP_FUNCTIONS_H

#include "../../../layer_job_graph_types.h"

/**
 * @brief Returns an edge comparison function that always returns true.
 *
 * Returns a comparison function that matches any edge to any other edge,
 * effectively disabling edge-based filtering during isomorphism discovery.
 * This is the default behavior when no specific edge matching criteria are
 * needed, allowing the isomorphism to focus solely on vertex matching and
 * graph structure.
 *
 * The returned lambda ignores all parameters (both graphs and both edge
 * descriptors) and unconditionally returns true, meaning all edges are
 * considered equivalent for matching purposes.
 *
 * @return Edge comparison function that always returns true.
 *
 * @par Example
 * @code
 * EdgeCompFunction edge_comp_function() {
 *   return return_true();  // Match any edge to any edge
 * }
 * @endcode
 */
IsomorphismType::EdgeCompFunction return_true();

#endif