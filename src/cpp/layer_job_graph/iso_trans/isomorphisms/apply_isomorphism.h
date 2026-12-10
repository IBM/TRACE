/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file apply_isomorphism.h
 * @brief Functions for retrieving and applying graph isomorphisms to layer job graphs.
 *
 * This file provides the core API for applying registered isomorphisms to
 * TRACE layer job graphs. It handles isomorphism discovery, validation,
 * and graph transformation through both in-place updates and subgraph
 * replacement strategies.
 *
 * @see register_isomorphism.h
 * @see external/graph-hook-library/include/ghl/isomorphism/graph_isomorphisms.h
 */

#ifndef TRANSFORMATIONS_APPLY_ISOMORPHISM_H
#define TRANSFORMATIONS_APPLY_ISOMORPHISM_H

#include "../../layer_job_graph_types.h"

/**
 * @brief Retrieves a registered isomorphism by name and instantiates it.
 *
 * Looks up an isomorphism in the global registry and creates an instance
 * using the provided keyword arguments. The isomorphism must have been
 * previously registered using the REGISTER_ISOMORPHISM macro.
 *
 * @param isomorphism_name Name of the registered isomorphism (e.g., "expand_sum").
 * @param kwargs Python keyword arguments passed to the isomorphism factory function.
 * @return Shared pointer to the instantiated isomorphism.
 *
 * @par Example
 * @code
 * py::kwargs kwargs;
 * kwargs["system"] = system;
 * auto iso = get_isomorphism("expand_sum", kwargs);
 * @endcode
 *
 * @note If the isomorphism name is not found in the registry, the program
 *       will log an error via spdlog and terminate with exit(1).
 *
 * @see get_isomorphism_map()
 * @see REGISTER_ISOMORPHISM
 */
std::shared_ptr<IsomorphismType> get_isomorphism(const std::string& isomorphism_name, const py::kwargs& kwargs);

/**
 * @brief Applies an isomorphism transformation to a layer job graph.
 *
 * Discovers all instances of the isomorphism pattern in the graph and applies
 * the transformation iteratively until no more matches are found. The function
 * supports both in-place updates and subgraph replacement strategies depending
 * on the isomorphism implementation.
 *
 * The transformation process (per iteration):
 * 1. Resets the isomorphism's input graph to its original state
 * 2. Discovers isomorphism matches between the pattern and target graph.
 *   - At minimum, an isomorphism must match structurally. Optionally,
 *     vertex_comp_function and edge_comp_function functions may define per-node
 *     and per-edge matching criteria.
 *   - An optional is_isomorphism_valid function may be defined, which enables
 *     the user to define global matching criteria; for example, each node has a
 *     member value x, and the sum of node.x for all nodes in a potential match
 *     must sum to a certain number.
 *   - Once an match has been found, an optional specialize_isomorphism function
 *     may be defined, which enables the original isomorphism to be modified. For
 *     example, if a node of flavor a has been matched, specialize_isomorphism may
 *     expand the match to all surrounding nodes also of flavor a.
 * 4a. For a valid match, if the isomorphism has an inplace_update_function,
 * apply it directly.
 * 4b. Otherwise, follow the below steps:
 *   1. apply_isomorphism_to_graph: extract the subgraph of the input graph
 *   that matches the isomorphism. Returns the subgraph of the input graph that
 *   matches the isomorphism.
 *   2. construct_desired_graph: modify the returned subgraph to the user's needs
 *   3. replace_subgraph: insert the newly constructed subgraph into the input graph
 *   and disconnects (but doesn't remove) the old subgraph. Returns the list of
 *   disconnected nodes.
 *     - This step may also include an optional reconstruct_edges_function, which
 *     defines how edges incident to the old subgraph are connected to the new
 *     subgraph.
 *   4. Remove the nodes that were a part of the old subgraph.
 * 5. Performs topological sort after processing all matches
 * 6. Repeats until no more matches are found
 * 7. Performs final topological sort
 *
 * @param graph The layer job graph to transform (modified in place).
 * @param isomorphism The isomorphism to apply.
 * @param job_mapping Optional job mapping name to filter valid isomorphisms.
 *                    If provided, only isomorphisms that produce jobs with
 *                    this mapping are considered valid.
 * @param can_overlap If true, indicates that it is possible that two matches may
 * overlap.
 *
 * @par Implications of can_overlap
 * If matches can potentially overlap order matters when applying the transformation
 * pass. The currently enforced ordering is that first-found matches are transformed
 * first. When can_overlap is true, discover() will only return the first match,
 * reducing search overhead compared to finding all matches on every pass through the
 * pipeline. However, this is less efficient than when can_overlap is false, in which
 * discover will be called once and return all matches, with the pipeline applied to
 * each match. If it is known that matches won't overlap, setting can_overlap=false will
 * greatly reduce isomorphism latency. *
 *
 * @post The graph is topologically sorted after all transformations.
 * @post All matched subgraphs are replaced with their transformed equivalents.
 *
 * @par Example
 * @code
 * auto iso = get_isomorphism("expand_sum", kwargs);
 * apply_isomorphism(graph, iso, "alu_add", false);
 * @endcode
 *
 * @note The function modifies the graph in place and may remove vertices.
 * @note The discover call uses VF3 algorithm (use_vf3=true).
 * @note When job_mapping is provided, an internal validation function is used
 *       to filter isomorphisms based on whether they produce the specified job type.
 *       This is used in the lower_layers_to_jobs to apply mapping specific isomorphisms.
 * @see get_isomorphism()
 */
void apply_isomorphism(LayerJobGraph& graph, std::shared_ptr<IsomorphismType> isomorphism,
                       std::optional<std::string> job_mapping = std::nullopt, bool can_overlap = true);

#endif