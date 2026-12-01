/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file iso_trans_bindings.h
 * @brief Python bindings for isomorphisms and transformations.
 *
 * This file declares the function that registers Python bindings for both
 * isomorphism and transformation application functions. These bindings enable
 * Python code to invoke C++ graph modification operations on layer job graphs.
 *
 * The bindings expose two main functions to Python:
 * - `apply_isomorphism`: Pattern-based graph rewrites
 * - `apply_transformation`: Flexible graph modifications
 *
 * @see iso_trans_bindings.cpp
 * @see apply_isomorphism.h
 * @see apply_transformation.h
 */

#ifndef ISO_TRANS_BINDINGS_H
#define ISO_TRANS_BINDINGS_H
#include "../../utils/forward_decl/pybind11.h"

/**
 * @brief Registers Python bindings for isomorphisms and transformations.
 *
 * This function is called during module initialization to expose C++ graph
 * modification functions to Python. It registers two main functions:
 *
 * 1. `apply_isomorphism(graph, isomorphism_name, **kwargs)`:
 *    - Applies pattern-based graph rewrites using registered isomorphisms
 *    - Supports optional `can_overlap` parameter for overlapping matches
 *    - Automatically handles inplace update functions
 *
 * 2. `apply_transformation(graph, transformation_name, **kwargs)`:
 *    - Applies flexible graph modifications using registered transformations
 *    - Automatically injects `layer_job_graph` into kwargs
 *
 * @param m The pybind11 module to register bindings with.
 *
 * @par Python Usage Example
 * @code{.py}
 * import tracesim.trace_bindings as traceb
 *
 * # Apply a transformation
 * traceb.apply_transformation(
 *     graph,
 *     "split_sym_dim",
 *     system=system
 * )
 *
 * # Apply an isomorphism
 * traceb.apply_isomorphism(
 *     graph,
 *     "expand_sum",
 *     system=system
 * )
 * @endcode
 *
 * @note This function is typically called once during module initialization
 *       and should not be invoked directly by user code.
 *
 * @see apply_isomorphism()
 * @see apply_transformation()
 */
void iso_trans_bindings(py::module_& m);

#endif
