/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file placement.h
 * @brief Resource placement and path finding for job graph execution.
 *
 * This file defines utilities for placing jobs on hardware resources and
 * finding optimal paths through the system interconnect fabric. It includes
 * the ResourceManager singleton for tracking resource allocation and the
 * ResourceWrapper struct for managing resource assignment state.
 *
 * Key components:
 * - Path finding algorithms (shortest path, minimum hop)
 * - Resource vertex lookup by hierarchical path
 * - ResourceManager: Singleton for resource allocation tracking
 * - ResourceWrapper: Tracks individual resource assignment state
 *
 * @see ResourceNode
 * @see InterconnectEdge
 * @see System
 */

#ifndef PLACEMENT_H
#define PLACEMENT_H

#include "../system/system.h"
#include "../utils/forward_decl/pybind11.h"

using SystemVertex = ResourceExtendedSubGraph::VertexDescriptor;
using SystemEdge = ResourceExtendedSubGraph::EdgeDescriptor;

std::vector<SystemVertex> get_shortest_path(SystemVertex source, SystemVertex target, const ResourceExtendedSubGraph::GraphType& g);

/**
 * @brief Gets the system graph vertex from the resource path
 * @param path It is the resource path with an encoding from ancestors (looks like
 * `<resource_id>.<subresource_id>...<subsubsubsubresource_id>`)
 * @param system_graph system graph
 * @return vertex descriptor of the queried resource
 */
SystemVertex get_vertex_by_path(const std::string& path, const ResourceExtendedSubGraph::GraphType& system_graph);

/**
 * @brief Finds the path for a transfer job the min number of hops
 * @param source descriptor to source resource in the system graph
 * @param target descriptor to target resource in the system graph
 * @param g system graph
 * @returns a vector of nodes to be passed through for min latency path
 */
std::vector<SystemVertex> get_min_hop_path(SystemVertex source, SystemVertex target, const ResourceExtendedSubGraph::GraphType& g);

/**
 * @brief Extracts a pair with the vector of interconnects and a vector of resource nodes from a path
 * @param path vector of system graph nodes
 * @param g system graph
 */
std::pair<std::vector<std::shared_ptr<InterconnectEdge>>, std::vector<std::shared_ptr<ResourceNode>>> get_resources_by_path(
    std::vector<SystemVertex>& path, const ResourceExtendedSubGraph::GraphType& g);

/**
 * @class ResourceManager
 * @brief Singleton manager for hardware resource allocation and tracking.
 *
 * ResourceManager maintains global state for resource allocation across
 * multiple torch.compile calls with the TRACE backend. It tracks which
 * resources support which operations, manages resource assignment, and
 * provides resource allocation based on proximity to reference vertices.
 *
 * The manager uses a singleton pattern to ensure consistent resource
 * tracking across the entire compilation session.
 *
 * @par Thread Safety
 * ResourceManager is not thread-safe. External synchronization is required
 * if accessed from multiple threads.
 */
class ResourceManager {
  /**
   * @brief Wrapper struct for tracking resource assignment state.
   *
   * ResourceWrapper encapsulates a system vertex representing a hardware
   * resource along with its assignment status. This allows the ResourceManager
   * to track which resources have been allocated to jobs and which remain
   * available for assignment.
   */
  struct ResourceWrapper {
    /**
     * @brief System graph vertex descriptor for the resource.
     *
     * The vertex descriptor identifies the resource's location in the
     * system graph. A value of -1 indicates an uninitialized or invalid
     * resource.
     */
    SystemVertex vertex = -1;

    /**
     * @brief Flag indicating whether this resource has been assigned to a job.
     *
     * When true, the resource is currently allocated. Currently this variable is not
     * actually used in the codebase.
     */
    bool isAssigned = false;
  };
  std::vector<std::vector<unsigned int>> resource_distances;
  // System vertex to supported ops lookup, ideally this should be a part of the resource class
  std::vector<std::unordered_map<std::string, std::shared_ptr<Op>>> ops;
  // A lookup table to get resources that support a given operation
  std::unordered_map<std::string, std::list<ResourceWrapper>> op_resources;
  // Keep track of used/assigned immutable resources.
  /// TODO: We might not need this
  std::unordered_set<SystemVertex> used_immutable_resources;

  ResourceManager() = default;
  ResourceManager(ResourceManager const&) = delete;
  ResourceManager& operator=(const ResourceManager&) = delete;

 public:
  static ResourceManager& getInstance() {
    static ResourceManager instance;
    return instance;
  }

  void init(const std::shared_ptr<System>& system);

  /// @brief Get closest resource for the requested op, never returning one of the excluded resources
  SystemVertex allocateResource(std::string const& op, SystemVertex ref_vertex, const std::unordered_set<SystemVertex>& excluded = {});

  std::shared_ptr<Op> getOp(SystemVertex v, std::string const& opName);
};
#endif  // PLACEMENT_H