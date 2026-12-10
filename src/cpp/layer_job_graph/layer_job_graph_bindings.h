/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file layer_job_graph_bindings.h
 * @brief Python bindings for layer job graph components.
 *
 * This file declares the binding functions that expose C++ layer job graph
 * classes and utilities to Python via pybind11. These bindings enable Python
 * code to construct, manipulate, and execute layer job graphs, as well as
 * manage resource allocation and edge dependencies.
 *
 * The bindings are organized into three main categories:
 * - LayerJobGraph and related types (graph construction, execution, placement)
 * - Edge types and scheduling dependencies (Dependency, SchedulingDependencyType)
 * - Resource management (ResourceManager singleton)
 *
 * @see layer_job_graph_bindings.cpp
 * @see LayerJobGraph
 * @see Dependency
 * @see ResourceManager
 */

#ifndef LAYER_JOB_GRAPH_BINDINGS_H
#define LAYER_JOB_GRAPH_BINDINGS_H
#include "../utils/forward_decl/pybind11.h"

/**
 * @brief Registers LayerJobGraph and related types with the Python module.
 *
 * Exposes the following to Python:
 * - EdgeDescriptor (VertexPairType): Edge descriptor for graph construction
 * - archive_type enum: Serialization format options (BINARY, JSON)
 * - MappingPreference enum: Hardware preference hints (ANALOG, DIGITAL, ANY)
 * - LayerJobGraph class: Main graph class with all methods
 *
 * @param m Python module to register bindings with
 *
 * @par Exposed LayerJobGraph Methods
 * - Constructors (empty, from system, from vertices/edges)
 * - Graph access (get_base_graph_by_reference, get_base_graph_by_value, set_base_graph)
 * - Visualization (print_dfs_graph, write_graph)
 * - Execution (execute, execute_restricted)
 * - Compilation pipeline (map_jobs, place_jobs, set_placement, set_routing)
 * - Utilities (topological_sort_longest_path, merge, save_graph, load_graph)
 *
 * @see layer_job_graph_bindings.cpp
 * @see LayerJobGraph
 */
void layer_job_graph_bindings(py::module_& m);

/**
 * @brief Registers edge types and scheduling dependencies with the Python module.
 *
 * Exposes the following to Python:
 * - SchedulingDependencyType enum: Scheduling constraint types
 *   - ATOMIC: Jobs must execute atomically without interleaving
 *   - SYNCHRONOUS: Jobs must execute in strict order
 *   - UNSPECIFIED: Default scheduling behavior
 * - Dependency class: Data and scheduling dependency edges
 *   - Constructor with id, argument_tag, data_dependency, scheduling_dependency_type
 *   - argumentTag() getter and setter
 *   - schedulingDependencyType() getter and setter
 *
 * @param m Python module to register bindings with
 *
 * @see Dependency
 * @see SchedulingDependencyType
 */
void edge_bindings(const py::module_& m);

/**
 * @brief Registers ResourceManager singleton with the Python module.
 *
 * Exposes the ResourceManager singleton to Python, enabling:
 * - get_instance(): Access to the singleton instance
 * - init(system): Initialize resource tracking with a System specification
 *
 * The ResourceManager maintains global state for resource allocation across
 * multiple torch.compile calls, tracking which resources support which
 * operations and managing proximity-based resource assignment.
 *
 * @param m Python module to register bindings with
 *
 * @par Python Usage Example
 * @code{.python}
 * import tracesim.trace_bindings as traceb
 *
 * # Initialize resource manager with system
 * resource_mgr = traceb.ResourceManager.get_instance()
 * resource_mgr.init(system)
 * @endcode
 *
 * @see ResourceManager
 * @see placement.h
 */
void resource_manager_bindings(const py::module_& m);

#endif