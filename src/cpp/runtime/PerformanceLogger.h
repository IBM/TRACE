/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file PerformanceLogger.h
 * @brief Performance metrics collection and YAML export for scheduled layer job graphs.
 *
 * This file defines the PerformanceLogger class, which analyzes scheduled execution
 * to extract hardware resource utilization, energy consumption, and timing metrics.
 * It produces hierarchical YAML reports suitable for performance analysis, energy
 * estimation, and visualization of hardware utilization patterns.
 *
 * Key features:
 * - **Resource utilization tracking**: Records active cycles for all computational resources
 * - **Interconnect activity tracking**: Records active cycles for all data transfer paths
 * - **Energy metrics**: Exports static and dynamic energy consumption per resource
 * - **Interval merging**: Optional coalescing of overlapping execution intervals
 * - **Hierarchical output**: YAML structure mirrors hardware topology for easy analysis
 *
 * @par Workflow
 * 1. Schedule the LayerJobGraph using a scheduler
 * 2. Create a PerformanceLogger with the scheduled graph
 * 3. Call run() to generate the YAML performance report
 * 4. Analyze the report for bottlenecks, energy hotspots, or utilization patterns
 *
 * @par Output Structure
 * The generated YAML file contains:
 * - Nested resource hierarchy matching hardware topology (e.g., node.cluster.resource)
 * - Per-resource metrics: static_energy, dynamic_energy, area, gatable flag
 * - Active cycle intervals: [[start1, end1], [start2, end2], ...]
 * - Interconnect section with similar metrics for data transfer paths
 *
 * @see PerformanceLogger
 * @see EdgeSourceTarget
 * @see LayerJobGraph
 * @see Job
 * @see TransferJob
 */

#ifndef RUNTIME_PERFORMANCE_LOGGER_H
#define RUNTIME_PERFORMANCE_LOGGER_H

#include <yaml-cpp/yaml.h>
#include "../utils/interval.h"

class LayerJobGraph;
class Op;
class TransferJob;
class InterconnectEdge;
class ResourceNode;

/**
 * @struct EdgeSourceTarget
 * @brief Aggregates interconnect edge with its source and target resource nodes.
 *
 * This structure bundles an InterconnectEdge with its endpoint ResourceNodes,
 * simplifying the tracking and serialization of interconnect performance metrics.
 * Used internally by PerformanceLogger to maintain the relationship between
 * edges and their connected resources.
 *
 * @see PerformanceLogger::populate_interconnect_edges()
 * @see PerformanceLogger::populate_transfer_yaml()
 */
struct EdgeSourceTarget {
  std::shared_ptr<InterconnectEdge> edge;  ///< The interconnect edge being tracked
  std::shared_ptr<ResourceNode> source;    ///< Source resource node of the edge
  std::shared_ptr<ResourceNode> target;    ///< Target resource node of the edge
};

/**
 * @class PerformanceLogger
 * @brief Collects and exports hardware resource utilization metrics to YAML.
 *
 * PerformanceLogger analyzes a scheduled LayerJobGraph to extract performance
 * metrics including resource utilization, interconnect activity, energy consumption,
 * and timing information. It produces a hierarchical YAML report suitable for
 * performance analysis, energy estimation, and hardware utilization visualization.
 *
 * The logger operates in two modes controlled by the `concat_active_time` parameter:
 * - **Merged mode** (concat_active_time=true): Coalesces overlapping/adjacent intervals
 *   into continuous active periods, useful for total utilization analysis
 * - **Discrete mode** (concat_active_time=false): Preserves individual job intervals,
 *   useful for detailed scheduling analysis and conflict detection
 *
 * @par Output Format
 * The generated YAML file contains a nested hierarchy mirroring the hardware topology:
 * @code{.yaml}
 * node0:
 *   mvm_cluster:
 *     tile_vmm:
 *       static_energy: 100
 *       dynamic_energy: 50
 *       area: 1000
 *       gatable: true
 *       active_cycles: [[0, 100], [200, 300]]
 * interconnects:
 *   mesh:
 *     node0<mesh_link>node1:
 *       static_energy: 10
 *       dynamic_energy: 5
 *       gatable: false
 *       active_cycles: [[50, 150]]
 * @endcode
 *
 * @par Usage Example
 * @code{.cpp}
 * // Schedule the graph
 * BareBonesScheduler scheduler(graph.get_base_graph());
 * scheduler.schedule();
 *
 * // Generate performance report
 * PerformanceLogger logger(graph);
 * logger.run("performance_report.yaml", true);  // Merged intervals
 * @endcode
 *
 * @see LayerJobGraph
 * @see Job
 * @see TransferJob
 * @see Op
 * @see InterconnectEdge
 */
class PerformanceLogger {
  /**
   * @brief The graph representing the layer jobs and their dependencies
   */
  std::shared_ptr<LayerJobGraph> graph_;

  /**
   * @brief Map of stateful resources and their corresponding operations
   *
   * This map stores all the stateful resources (like memory units, processing units)
   * that are tracked during execution along with their associated operations.
   */
  std::map<std::string, std::shared_ptr<Op>> stateful_resources_;

  /**
   * @brief Map of interconnect edges and their source/target resource nodes
   *
   * This map stores information about all interconnect edges in the system,
   * including the edge itself, its source node, and target node.
   */
  std::map<std::string, EdgeSourceTarget> interconnect_edges_;

  /**
   * @brief Map of transfer jobs identified by source and target resource names
   *
   * This map stores all transfer jobs in the system, indexed by a pair of
   * source and target resource names for easy lookup and analysis.
   */
  std::map<std::pair<std::string, std::string>, std::shared_ptr<TransferJob>> transfer_jobs_;

  /**
   * @brief Map of active cycles for different identifiers
   *
   * This map tracks the active cycles for various resources and components
   * during execution, helping in identifying contention and scheduling conflicts.
   */
  std::map<std::string, std::set<Interval>> active_cycles_;

 public:
  /**
   * @brief Constructor for PerformanceLogger
   * @param graph The graph representing the layer jobs and their dependencies
   */
  explicit PerformanceLogger(std::shared_ptr<LayerJobGraph> graph) : graph_(graph) {}

  /**
   * @brief Orchestrates the complete performance logging pipeline and exports to YAML.
   *
   * This is the main entry point for performance logging. It executes the full pipeline:
   * 1. Discovers all stateful resources from the system graph
   * 2. Discovers all interconnect edges from the system graph
   * 3. Collects active cycles for each resource from scheduled jobs
   * 4. Collects active cycles for each interconnect from transfer jobs
   * 5. Serializes all metrics to a hierarchical YAML file
   *
   * The output file is created with parent directories if needed. The YAML structure
   * mirrors the hardware topology with dot-separated resource paths converted to
   * nested maps.
   *
   * @param path Output file path for the YAML report (default: "performance.yaml")
   * @param concat_active_time If true, merges overlapping/adjacent intervals; if false,
   *                           preserves discrete job intervals (default: true)
   *
   * @post YAML file created at specified path with complete performance metrics
   * @post Parent directories created if they don't exist
   */
  void run(const std::string& path = "performance.yaml", bool concat_active_time = true);

  /**
   * @brief Discovers and registers all stateful resources from the system graph.
   *
   * Iterates through all vertices in the system hardware graph and extracts Op
   * resources (computational units like VMM tiles, ALUs, etc.). Each discovered
   * resource is registered in stateful_resources_ by its full resource path name
   * (e.g., "node0.mvm_cluster.tile_vmm"). Also initializes empty interval sets
   * in active_cycles_ for each resource.
   *
   * @pre graph_->system() must be initialized with a valid System
   * @post stateful_resources_ populated with all Op resources from system graph
   * @post active_cycles_ initialized with empty interval sets for each resource
   *
   * @note This method asserts that no duplicate resource names exist
   */
  void populate_stateful_resources();

  /**
   * @brief Discovers and registers all interconnect edges from the system graph.
   *
   * Iterates through all edges in the system hardware graph and extracts
   * InterconnectEdge resources (data transfer paths like mesh links, buses, etc.).
   * Each edge is registered with its source and target ResourceNodes in the
   * interconnect_edges_ map. Also initializes empty interval sets in active_cycles_
   * using formatted names like "interconnects.{category}.{source}<{edge}>{target}".
   *
   * @pre graph_->system() must be initialized with a valid System
   * @post interconnect_edges_ populated with all InterconnectEdge resources
   * @post active_cycles_ initialized with empty interval sets for each interconnect
   *
   * @note This method asserts that no duplicate edges exist
   */
  void populate_interconnect_edges();

  /**
   * @brief Collects execution intervals for all stateful resources from scheduled jobs.
   *
   * Scans the layer job graph for Job vertices (excluding TransferJobs) and records
   * their execution time intervals [startTime, endTime] for the bound Op resource.
   * Intervals are either merged (concat_active_time=true) or kept discrete
   * (concat_active_time=false).
   *
   * @param concat_active_time If true, calls insert_active_cycles() to merge overlapping
   *                           intervals; if false, directly inserts discrete intervals
   *
   * @pre populate_stateful_resources() must have been called
   * @pre Jobs must be scheduled (have valid start/end times)
   * @post active_cycles_ populated with execution intervals for each resource
   *
   * @see insert_active_cycles()
   */
  void populate_active_cycles_for_resources(bool concat_active_time);

  /**
   * @brief Collects execution intervals for all interconnects from transfer jobs.
   *
   * Scans the layer job graph for TransferJob vertices and records their execution
   * time intervals [startTime, endTime] for each interconnect resource used in the
   * transfer path. A single transfer job may use multiple interconnects if it spans
   * multiple hops. Intervals are either merged or kept discrete based on the parameter.
   *
   * @param concat_active_time If true, calls insert_active_cycles() to merge overlapping
   *                           intervals; if false, directly inserts discrete intervals
   *
   * @pre populate_interconnect_edges() must have been called
   * @pre TransferJobs must be scheduled and have assigned interconnect resources
   * @post active_cycles_ populated with execution intervals for each interconnect
   *
   * @see insert_active_cycles()
   * @see TransferJob::interconnectResources()
   */
  void populate_active_cycles_for_transfers(bool concat_active_time);

  /**
   * @brief Merges a new interval into the active cycles set, coalescing overlaps.
   *
   * Implements an interval merging algorithm that maintains a canonical set of
   * non-overlapping intervals. When a new interval is inserted:
   * - Intervals completely before the new one are preserved
   * - Intervals completely after the new one trigger insertion and continuation
   * - Overlapping or adjacent intervals are merged by extending boundaries
   *
   * This ensures the active_cycles_ map contains the minimal set of intervals
   * covering all active periods, useful for computing total utilization.
   *
   * @param interval The new time interval to insert (must have start <= end)
   * @param identifier Resource or interconnect identifier (key in active_cycles_)
   *
   * @pre interval.start() <= interval.end()
   * @pre identifier must exist in active_cycles_ map
   * @post active_cycles_[identifier] contains merged intervals including the new one
   * @post Intervals with negative times are skipped (unscheduled jobs)
   */
  void insert_active_cycles(Interval interval, const std::string& identifier);

  /**
   * @brief Serializes a stateful resource's metrics to the YAML hierarchy.
   *
   * Converts a resource's dot-separated path (e.g., "node0.cluster.vmm") into
   * nested YAML maps and populates the leaf node with performance metrics:
   * - static_energy: Static power consumption
   * - dynamic_energy: Dynamic power consumption per operation
   * - area: Physical area in implementation units
   * - gatable: Whether the resource can be power-gated
   * - active_cycles: List of [start, end] interval pairs
   *
   * @param root Root YAML node to populate (modified in place)
   * @param resource The Op resource to serialize
   *
   * @pre resource must exist in stateful_resources_
   * @pre active_cycles_ must contain intervals for resource->getResourceName()
   * @post root contains nested structure with resource metrics at the leaf
   */
  void populate_resource_yaml(YAML::Node root, std::shared_ptr<Op> resource);

  /**
   * @brief Serializes an interconnect's metrics to the YAML hierarchy.
   *
   * Converts an interconnect's formatted name (e.g., "interconnects.mesh.node0<link>node1")
   * into nested YAML maps and populates the leaf node with performance metrics:
   * - static_energy: Static power consumption
   * - dynamic_energy: Dynamic power consumption per transfer
   * - gatable: Whether the interconnect can be power-gated
   * - active_cycles: List of [start, end] interval pairs
   *
   * Note: The area field is commented out in the implementation as "To be added".
   *
   * @param root Root YAML node to populate (modified in place)
   * @param edge_struct EdgeSourceTarget containing the interconnect and its endpoints
   *
   * @pre edge_struct.edge must exist in interconnect_edges_
   * @pre active_cycles_ must contain intervals for the formatted interconnect name
   * @post root contains nested structure under "interconnects" with edge metrics
   */
  void populate_transfer_yaml(YAML::Node root, EdgeSourceTarget& edge_struct);
};

#endif