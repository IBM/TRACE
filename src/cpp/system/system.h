/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file system.h
 * @brief Top-level hardware system representation and management.
 *
 * This file defines the System class which serves as the top-level container
 * for the complete hardware architecture. The System manages:
 * - Hierarchical resource structure (chips, cores, compute units, etc.)
 * - Operation implementations (mapping high-level ops to hardware units)
 * - System graph representation for visualization and analysis
 *
 * The System is typically constructed from YAML configuration files that
 * specify the hardware hierarchy, interconnections, and operation mappings.
 *
 * @see ResourceNode
 * @see Implementor
 * @see InterconnectEdge
 */

#ifndef SYSTEM_SYSTEM_H
#define SYSTEM_SYSTEM_H

#include <map>
#include <memory>
#include <vector>
#include "../utils/forward_decl/boost.h"
#include "resource_node.h"
namespace ghl {
template <typename VertexProperties, typename DirectionProperty, typename EdgeProperties>
class ExtendedSubGraph;
class PrimitiveEdge;
}  // namespace ghl
class ResourceNode;
class Fabric;
class Implementor;

/// Maps high-level operation names to lists of hardware implementation names
using ImplementationMap = std::map<std::string, std::vector<std::string>, std::less<>>;

/// Maps operation names to Implementor objects defining hardware characteristics
using OpMap = std::map<std::string, std::shared_ptr<Implementor>, std::less<>>;

/// Boost graph type for the complete system hierarchy with resources and interconnects
using ResourceExtendedSubGraph = ghl::ExtendedSubGraph<std::shared_ptr<ResourceNode>, b::bidirectionalS, std::shared_ptr<InterconnectEdge>>;
/**
 * @class System
 * @brief Top-level container for the complete hardware system architecture.
 *
 * The System class represents the entire hardware platform, managing:
 * - **Resource Hierarchy**: Tree of ResourceNodes from chip down to individual units
 * - **Operation Mapping**: Links between high-level operations and hardware implementations
 * - **System Graph**: Boost graph representation for analysis and visualization
 *
 * The System is constructed from YAML configuration that specifies:
 * - Hardware resources and their hierarchical organization
 * - Interconnections between resources
 * - Supported operations and their hardware implementations
 * - Performance and energy characteristics
 *
 * @par Construction Flow
 * 1. Parse YAML to create ResourceNode hierarchy
 * 2. Build operation implementation mappings
 * 3. Construct system graph with proper vertex IDs
 * 4. Verify configuration validity
 *
 * @par Usage
 * The System is used throughout compilation:
 * - **Mapping**: Find resources that support required operations
 * - **Placement**: Assign jobs to specific hardware units
 * - **Routing**: Find paths between resources for data transfers
 * - **Scheduling**: Track resource usage and resolve conflicts
 *
 * @see ResourceNode
 * @see Implementor
 * @see InterconnectEdge
 */
class System {

  /**
   * @brief Root of the resource hierarchy.
   *
   * Points to the top-level ResourceNode (typically representing the chip
   * or system). All other resources are descendants of this root node.
   * The hierarchy is traversed for resource lookup, verification, and
   * graph construction.
   */
  std::shared_ptr<ResourceNode> node_;

  /**
   * @brief Map of operation names to hardware implementors.
   *
   * Keys are operation identifiers (e.g., "alu_add", "vmm_unit").
   * Values are Implementor objects specifying hardware characteristics
   * like width, latency, energy, and transformations.
   *
   * Used during mapping to find hardware units that can execute
   * specific operations.
   */
  OpMap ops_;

  /**
   * @brief Map of high-level operations to hardware implementations.
   *
   * Keys are framework operation names (e.g., PyTorch ops like "add", "matmul").
   * Values are lists of system-defined operation names that can implement them.
   *
   * Example: "matmul" -> ["vmm_unit", "systolic_array"]
   *
   * Used during compilation to translate high-level operations into
   * hardware-specific implementations.
   */
  ImplementationMap implementations_;

  /**
   * @brief Boost graph representation of the complete system.
   *
   * Contains all resources as vertices and interconnects as edges, with
   * proper hierarchical subgraph structure. Built by construct_system_graph()
   * and used for:
   * - Visualization (Graphviz output)
   * - Pathfinding (routing data transfers)
   * - Analysis (resource connectivity, hierarchy traversal)
   *
   * Written to "debug/system_graph" for inspection.
   */
  std::shared_ptr<ResourceExtendedSubGraph> system_graph_ = std::make_shared<ResourceExtendedSubGraph>();

 public:
  /**
   * @brief Constructs a System from hardware specification.
   *
   * Creates the complete system representation by:
   * 1. Storing the resource hierarchy root
   * 2. Storing operation implementation mappings
   * 3. Building the system graph with proper vertex IDs
   *
   * The constructor calls construct_system_graph() which recursively
   * processes the resource hierarchy to create a flat Boost graph
   * representation suitable for analysis and visualization.
   *
   * @param node Root ResourceNode of the hardware hierarchy.
   * @param ops Map of operation names to Implementor specifications.
   * @param implementations Map of high-level ops to hardware implementations.
   */
  System(const std::shared_ptr<ResourceNode>& node, const OpMap& ops, const ImplementationMap& implementations)
      : node_(node), ops_(ops), implementations_(implementations) {
    construct_system_graph();
  }

  /**
   * @brief Gets the root resource node.
   *
   * @return Const reference to the shared_ptr of the root of the resource hierarchy.
   */
  const std::shared_ptr<ResourceNode>& resource_node() const { return node_; }

  /**
   * @brief Gets the operation implementors map.
   *
   * @return Const reference to the map of operation names to Implementors.
   */
  const OpMap& ops() const { return ops_; }

  /**
   * @brief Gets the implementation mappings.
   *
   * @return Const reference to the map of high-level ops to hardware implementations.
   */
  const ImplementationMap& implementations() const { return implementations_; }

  /**
   * @brief Verifies the entire system configuration.
   *
   * Recursively validates the complete hardware hierarchy by calling
   * node_->verify(), which checks:
   * - All ResourceNodes have valid configurations
   * - All Ops have positive width, pipeline stages, and non-negative energy
   * - All latencies are non-negative
   *
   * Should be called after system construction to catch configuration
   * errors before compilation begins.
   *
   errors::Runtime If any resource configuration is invalid.
   */
  void verify() const;

  /**
   * @brief Finds a resource by its hierarchical ID path.
   *
   * Parses a dot-separated path of resource IDs (e.g., "0.2.5") and
   * traverses the hierarchy to find the corresponding ResourceNode.
   *
   * @param identifier_list Dot-separated string of resource IDs.
   * @return Pointer to the found ResourceNode.
   * @throws errors::Runtime If path is empty
   * @throws errors::Key If resource not found.
   */
  std::shared_ptr<ResourceNode> getResource(const std::string& identifier_list);

  /**
   * @brief Finds an interconnect edge by its path representation.
   *
   * Parses a string in format "source_path<name>target_path" to locate
   * the corresponding InterconnectEdge in the system graph. Sets the
   * edge's resource pointers before returning.
   *
   * Example: "0.2.5<bus>0.2.7" finds the bus from resource 0.2.5 to 0.2.7.
   *
   * @param identifier_list String in format "src<name>trg".
   * @return Pointer to the found InterconnectEdge.
   * @throws errors::Key If format is invalid or edge not found.
   */
  std::shared_ptr<InterconnectEdge> getInterconnectEdge(const std::string& identifier_list);

  /**
   * @brief Gets the system graph representation.
   *
   * @return Pointer to the Boost graph containing all resources and interconnects.
   */
  const std::shared_ptr<ResourceExtendedSubGraph>& graph() const { return system_graph_; }

  /**
   * @brief Recursively adds resource subgraphs to the system graph.
   *
   * Helper function for construct_system_graph() that processes the resource
   * hierarchy recursively. For each resource:
   * - If leaf (no subresources): adds as vertex with resource_idx
   * - If container: creates subgraph and recursively processes children
   *
   * Maintains separate ID counters for leaf resources (resource_idx) and
   * container resources (subgraph_idx) to ensure proper graph structure.
   *
   * @param resource The ResourceNode to add.
   * @param curr_graph The current graph/subgraph to add to.
   * @param resource_idx Counter for leaf resource vertex IDs (incremented).
   * @param subgraph_idx Counter for container resource IDs (incremented).
   */
  void add_nested_subgraphs(const std::shared_ptr<ResourceNode>& resource, ResourceExtendedSubGraph::GraphType& curr_graph,
                            int& resource_idx, int& subgraph_idx);

  /**
   * @brief Constructs the system graph from the resource hierarchy.
   *
   * Builds a flat Boost graph representation from the hierarchical ResourceNode
   * structure by:
   * 1. Recursively adding all resources as vertices with proper IDs
   * 2. Creating hierarchical subgraphs for container resources
   * 3. Adding all interconnect edges from the resource hierarchy
   * 4. Updating graph attributes (assigns vertex IDs to resources)
   * 5. Writing graph to "debug/system_graph" for visualization
   *
   * Called automatically by the constructor.
   *
   */
  void construct_system_graph();
};

#endif