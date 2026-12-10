/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file apply_transformation.h
 * @brief Transformation application interface for layer job graph modifications.
 *
 * This file defines the core interface for applying transformations to layer job graphs.
 * Transformations are flexible, unstructured graph modifications that operate on the
 * entire graph structure, as opposed to isomorphisms which use pattern-based matching.
 *
 * The transformation system uses a registration pattern where transformations are
 * registered at static initialization time and invoked by name at runtime.
 *
 * @see register_transformation.h
 * @see REGISTER_TRANSFORMATION
 */

#ifndef TRANSFORMATIONS_APPLY_TRANSFORMATION_H
#define TRANSFORMATIONS_APPLY_TRANSFORMATION_H

#include <functional>
#include "../../layer_job_graph_types.h"

/**
 * @brief Function signature for transformation implementations.
 *
 * All transformations must conform to this signature, accepting Python keyword
 * arguments that provide the graph and any transformation-specific parameters.
 *
 * Common kwargs parameters:
 * - `layer_job_graph`: The LayerJobGraph to transform (always present)
 * - `system`: The System object defining hardware architecture
 * - `mappings`: Dictionary mapping layer IDs to hardware op names
 * - Additional transformation-specific parameters
 *
 * @par Example
 * @code
 * transformationFunctionSignature my_transform = [](const py::kwargs& kwargs) {
 *     LayerJobGraph& graph = kwargs["layer_job_graph"].cast<LayerJobGraph&>();
 *     System& system = kwargs["system"].cast<System&>();
 *     // Perform transformation...
 * };
 * @endcode
 */
using transformationFunctionSignature = std::function<void(const py::kwargs& kwargs)>;

/**
 * @brief Applies a registered transformation to a layer job graph.
 *
 * This function looks up a transformation by name in the global transformation
 * registry and invokes it with the provided keyword arguments. The transformation
 * modifies the graph in-place.
 *
 * @param transformation_name Name of the registered transformation to apply.
 * @param kwargs Python keyword arguments passed to the transformation function.
 *               Must include "layer_job_graph" and any transformation-specific parameters.
 *
 * @par Registered Transformations
 * Common transformations include:
 * - `"lower_layers_to_jobs"`: Converts VirtualNodes to concrete Jobs
 * - `"insert_transfer_jobs"`: Inserts data movement between placed jobs
 * - `"split_sym_dim"`: Resolves symbolic dimensions by replicating graph nodes
 * - `"resolve_sym_dims"`: Marks symbolic dimensions as resolved without replication
 *
 * @par Example
 * One can call apply_transformation directly, though its standard usage is via a
 * tranformations.yaml file.
 *
 * @code
 * py::kwargs kwargs;
 * kwargs["layer_job_graph"] = graph;
 * kwargs["system"] = system;
 * apply_transformation("lower_layers_to_jobs", kwargs);
 * @endcode
 *
 * @note If the transformation name is not found in the registry, the program
 *       will log an error and exit.
 *
 * @see get_transformation_map()
 * @see REGISTER_TRANSFORMATION
 */
void apply_transformation(const std::string& transformation_name, const py::kwargs& kwargs);

#endif