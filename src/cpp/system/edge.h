/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file edge.h
 * @brief Interconnect edge definitions for hardware resource connectivity.
 *
 * This file defines the InterconnectEdge class which represents physical
 * connections between hardware resources in the system. Interconnects have
 * bandwidth, latency, energy characteristics, and support various connectivity
 * patterns (unidirectional, bidirectional, dual).
 *
 * Interconnects are used during:
 * - Transfer job insertion (data movement between resources)
 * - Contention-aware scheduling (tracking occupancy)
 * - Energy modeling (dynamic and static power consumption)
 * - Performance analysis (latency calculation)
 *
 * @see ResourceNode
 * @see TransferJob
 * @see System
 */
#ifndef SYSTEM_EDGE_H
#define SYSTEM_EDGE_H
#include <iostream>
#include <map>
#include <vector>
#include "../utils/errors.h"
#include "../utils/forward_decl/edge_types.h"
#include "../utils/interval.h"

class ResourceNode;
class TransferJob;

/**
 * @enum InterconnectEdgeType
 * @brief Defines the directionality of interconnect edges.
 *
 * Interconnect edges can have different connectivity patterns:
 * - **UNI**: Unidirectional (one-way) connection
 * - **BI**: Bidirectional (two-way) connection using shared physical link
 * - **DUAL**: Dual independent connections (separate forward/reverse links)
 * - **UNDEFINED**: Type not specified
 *
 * For BI edges, the reverse direction shares the same physical resource,
 * so occupancy affects both directions. For DUAL edges, forward and reverse
 * are independent.
 */
enum class InterconnectEdgeType { UNI, BI, DUAL, UNDEFINED };
/**
 * @class InterconnectEdge
 * @brief Represents a physical connection between hardware resources.
 *
 * InterconnectEdge models the data paths between resources in the hardware
 * system, including buses, point-to-point links, and mesh interconnects.
 * Each edge has:
 * - **Bandwidth**: Data width in bits
 * - **Latency**: Transfer time (fixed or dynamic based on data size)
 * - **Energy**: Dynamic and static power consumption
 * - **Directionality**: UNI, BI, or DUAL connectivity
 * - **Staging**: Whether data can be buffered at the destination
 * - **Channels**: Number of parallel data paths
 *
 * The class supports:
 * - Contention-aware scheduling via occupancy tracking
 * - Dynamic latency calculation using Python lambdas
 * - Bidirectional modeling with reverse edge pairing
 * - Multi-channel parallelism for high-bandwidth links
 *
 * @par Usage in Transfer Jobs
 * When a transfer job moves data between resources, it uses one or more
 * interconnect edges. The more advanced schedulers track occupancy to
 * avoid conflicts and calculate total latency based on the path taken.
 *
 * @see ResourceNode
 * @see TransferJob
 * @see InterconnectEdgeType
 */
class InterconnectEdge : public ghl::PrimitiveEdge {

  /**
   * @brief Source vertex descriptor in the system graph.
   *
   * Index of the source ResourceNode in the Boost graph structure.
   * Set during graph construction.
   */
  unsigned src_ = -1;

  /**
   * @brief Target vertex descriptor in the system graph.
   *
   * Index of the target ResourceNode in the Boost graph structure.
   * Set during graph construction.
   */
  unsigned trg_ = -1;

  /**
   * @brief Name identifier for this interconnect.
   *
   * Used for debugging, visualization, and lookup. Should be unique
   * within a resource's edges but can repeat across different resources.
   */
  std::string name_ = "";

  /**
   * @brief Interconnect type classification from system YAML.
   *
   * Examples: "bus", "mesh", "p2p", "noc". Currently not actively used
   * in scheduling logic but available for future extensions and analysis.
   */
  std::string type_ = "";

  /**
   * @brief Directionality of the interconnect.
   *
   * Determines how data can flow:
   * - UNI: One direction only
   * - BI: Both directions sharing physical link
   * - DUAL: Independent forward/reverse links
   */
  InterconnectEdgeType interconnect_edge_type_ = InterconnectEdgeType::UNDEFINED;

  /**
   * @brief Data path width in bits.
   *
   * Represents the bandwidth of the interconnect. Used in latency
   * calculations when transfer time depends on data size and width.
   */
  int width_ = 0;

  /**
   * @brief Number of pipeline stages in the interconnect.
   *
   * Affects throughput and latency characteristics. A pipelined
   * interconnect can have multiple transfers in flight simultaneously.
   */
  int pipeline_stages_ = 0;

  /**
   * @brief Fixed transfer latency in cycles.
   *
   * Used when latency_lambda_ is empty. Represents the time to transfer
   * data across this interconnect, independent of data size.
   */
  latency_t base_latency_ = 0;

  /**
   * @brief Python code for dynamic latency calculation.
   *
   * When non-empty, this Python code is executed to compute latency
   * based on the transfer job characteristics. The code has access to:
   * - `interconnect`: This InterconnectEdge object
   * - `job`: The TransferJob being scheduled
   * - Must set `result` variable with computed latency
   *
   *
   * Example: Latency proportional to data size divided by bandwidth.
   */
  std::string latency_lambda_ = "";

  std::map<std::shared_ptr<const TransferJob>, latency_t> job_latencies_;
  /**
   * @brief Whether data can be staged (buffered) at the destination.
   *
   * When true, indicates a buffer/register exists at the interconnect's
   * end to temporarily store data. This affects transfer job splitting:
   * multi-hop transfers can be broken into separate job chains at
   * staging points, enabling pipelined data movement.
   *
   * @see insert_transfer_jobs.cpp
   */
  bool staging_ = true;

  /**
   * @brief Dynamic energy consumed per transfer.
   *
   * Energy cost in appropriate units (e.g., pJ) for actively transferring
   * data across this interconnect. Scales with usage.
   */
  float dynamic_energy_ = 0.0;

  /**
   * @brief Static (leakage) energy per time unit.
   *
   * Continuous energy consumption when the interconnect exists, regardless
   * of whether it's actively transferring data.
   */
  float static_energy_ = 0.0;

  /**
   * @brief Whether the interconnect can be power-gated when idle.
   *
   * If true, static energy can be eliminated during idle periods through
   * power gating.
   */
  bool gatable_ = false;

  /**
   * @brief Type of scheduling dependency edge to create after transfers.
   *
   * Specifies what kind of dependency should follow a transfer job using
   * this interconnect. Used to enforce ordering constraints in the schedule.
   *
   * @see insert_transfer_jobs.cpp
   */
  SchedulingDependencyType following_edge_type_ = SchedulingDependencyType::UNSPECIFIED;

  /**
   * @brief Source resource node pointer.
   *
   * Points to the ResourceNode at the start of this interconnect.
   * Set after graph construction to enable resource path queries.
   */
  std::shared_ptr<ResourceNode> prev_resource_ = nullptr;

  /**
   * @brief Destination resource node pointer.
   *
   * Points to the ResourceNode at the end of this interconnect.
   * Set after graph construction to enable resource path queries.
   */
  std::shared_ptr<ResourceNode> next_resource_ = nullptr;

  /**
   * @brief Reverse direction interconnect for bidirectional edges.
   *
   * For BI edges, points to the opposite-direction edge that shares the
   * same physical link. When one direction is occupied, the reverse is
   * also considered occupied. Nullptr for UNI edges or independent DUAL edges.
   */
  std::shared_ptr<InterconnectEdge> reverse_ = nullptr;

  /**
   * @brief Time intervals when this interconnect is occupied.
   *
   * Multiset of [start, end) intervals tracking when transfer jobs are
   * using this interconnect. Used for contention-aware scheduling to
   * detect and avoid resource conflicts. Cleared between scheduling runs.
   */
  std::multiset<Interval> occupancy_intervals_;

  /**
   * @brief Performance report category for this interconnect.
   *
   * Groups interconnects in performance output files. Examples:
   * "on_chip", "off_chip", "dram", "cache". Defaults to "uncategorized".
   */
  std::string report_category_ = "uncategorized";

  /**
   * @brief Number of parallel channels on this interconnect.
   *
   * When > 1, up to channels_ transfer jobs can use this interconnect
   * simultaneously without contention. Enables modeling of multi-lane
   * buses or parallel links. Defaults to 1 (single-channel).
   */
  uint64_t channels_ = 1;

 public:
  /**
   * @brief Default constructor creating an uninitialized interconnect.
   */
  InterconnectEdge() = default;

  /**
   * @brief Constructs an InterconnectEdge with full specification.
   *
   * This is the primary constructor used when building the system from YAML.
   * All interconnect properties are specified at construction time.
   *
   * @param src Source vertex descriptor in the graph.
   * @param trg Target vertex descriptor in the graph.
   * @param name Interconnect name identifier.
   * @param type Interconnect type classification (e.g., "bus", "mesh").
   * @param interconnect_edge_type Directionality (UNI/BI/DUAL).
   * @param width Data path width in bits.
   * @param base_latency Fixed transfer latency in cycles.
   * @param pipeline_stages Number of pipeline stages (-1 if not pipelined).
   * @param latency_lambda Python code for dynamic latency calculation.
   * @param staging Whether data can be buffered at destination.
   * @param dynamic_energy Energy per transfer.
   * @param static_energy Leakage energy per time unit.
   * @param gatable Whether interconnect can be power-gated.
   * @param following_edge_type Type of dependency edge to create after transfers.
   * @param report_category Performance report category.
   * @param channels Number of parallel channels (default: 1).
   */
  InterconnectEdge(unsigned src, unsigned trg, const std::string& name = "", const std::string& type = "",
                   InterconnectEdgeType interconnect_edge_type = InterconnectEdgeType::BI, int width = 0, latency_t base_latency = 0,
                   int pipeline_stages = -1, const std::string& latency_lambda = "", bool staging = true, float dynamic_energy = 0.0,
                   float static_energy = 0.0, bool gatable = false,
                   SchedulingDependencyType following_edge_type = SchedulingDependencyType::UNSPECIFIED,
                   const std::string& report_category = "uncategorized", uint64_t channels = 1)
      : src_(src),
        trg_(trg),
        name_(name),
        type_(type),
        interconnect_edge_type_(interconnect_edge_type),
        width_(width),
        base_latency_(base_latency),
        pipeline_stages_(pipeline_stages),
        latency_lambda_(latency_lambda),
        staging_(staging),
        dynamic_energy_(dynamic_energy),
        static_energy_(static_energy),
        gatable_(gatable),
        following_edge_type_(following_edge_type),
        report_category_(report_category),
        channels_(channels) {}

  /**
   * @brief Copy constructor creating a duplicate interconnect.
   *
   * Creates a new InterconnectEdge with the same properties as the source.
   * Note: Does not copy occupancy intervals or resource pointers, as these
   * are runtime state that should be reinitialized.
   *
   * @param other The InterconnectEdge to copy.
   */
  InterconnectEdge(const InterconnectEdge& other)
      : src_(other.src_),
        trg_(other.trg_),
        name_(other.name_),
        type_(other.type_),
        interconnect_edge_type_(other.interconnect_edge_type_),
        width_(other.width_),
        base_latency_(other.base_latency_),
        pipeline_stages_(other.pipeline_stages_),
        latency_lambda_(other.latency_lambda_),
        staging_(other.staging_),
        dynamic_energy_(other.dynamic_energy_),
        static_energy_(other.static_energy_),
        gatable_(other.gatable_),
        following_edge_type_(other.following_edge_type_),
        report_category_(other.report_category_),
        channels_(other.channels_) {};

  /**
   * @brief Gets the source vertex descriptor.
   * @return Source vertex index in the graph.
   */
  unsigned src() const { return src_; }

  /**
   * @brief Gets the target vertex descriptor.
   * @return Target vertex index in the graph.
   */
  unsigned trg() const { return trg_; }

  /**
   * @brief Gets the interconnect name.
   * @return Name identifier string.
   */
  const std::string& name() const { return name_; }

  /**
   * @brief Gets the interconnect type classification.
   * @return Type string (e.g., "bus", "mesh").
   */
  const std::string& type() const { return type_; }

  /**
   * @brief Converts the interconnect edge type to a string.
   *
   * @return "UNI", "BI", "DUAL", or "UNDEFINED".
   * @throws errors::NotImplemented If edge type is unrecognized.
   */
  std::string interconnectEdgeTypeString() const {
    switch (interconnect_edge_type_) {
      case InterconnectEdgeType::UNI:
        return "UNI";
      case InterconnectEdgeType::BI:
        return "BI";
      case InterconnectEdgeType::DUAL:
        return "DUAL";
      case InterconnectEdgeType::UNDEFINED:
        return "UNDEFINED";
      default:
        throw errors::NotImplemented("Unrecognized interconnect edge type");
    }
  }

  /**
   * @brief Gets the data path width.
   * @return Width in bits.
   */
  int width() const { return width_; }

  /**
   * @brief Gets the number of parallel channels.
   * @return Channel count.
   */
  uint64_t channels() const { return channels_; }

  /**
   * @brief Sets the number of parallel channels.
   * @param channels New channel count.
   */
  void channels(uint64_t channels) { channels_ = channels; }

  /**
   * @brief Gets the number of pipeline stages.
   * @return Pipeline stage count (-1 if not pipelined).
   */
  int pipelineStages() const { return pipeline_stages_; }

  /**
   * @brief Sets the number of pipeline stages.
   * @param pipeline_stages New pipeline stage count.
   */
  void pipelineStages(int pipeline_stages) { pipeline_stages_ = pipeline_stages; }

  /**
   * @brief Gets the base (fixed) latency.
   * @return Latency in cycles.
   */
  latency_t base_latency() const { return base_latency_; }

  /**
   * @brief Gets the latency lambda code.
   * @return Python code string for dynamic latency calculation.
   */
  const std::string& latency_lambda() const { return latency_lambda_; }

  /**
   * @brief Calculates the transfer latency for a specific job.
   *
   * If the job has zero-dimension tensors, returns 0 (no-op transfer).
   * If latency_lambda_ is empty, returns base_latency_. Otherwise, executes
   * the Python lambda with access to:
   * - `interconnect`: This InterconnectEdge object
   * - `job`: The TransferJob being scheduled
   * - Must set `result` variable with computed latency
   *
   * @param job The transfer job to calculate latency for.
   * @return Computed latency in cycles.
   * @throws pybind11::error_already_set If Python execution fails.
   * @throws errors::Key if latency lambda doesn't set result.
   */
  latency_t latency(const std::shared_ptr<const TransferJob>& job);

  /**
   * @brief Gets the interconnect edge type enum.
   * @return InterconnectEdgeType value.
   */
  InterconnectEdgeType interconnectEdgeType() const { return interconnect_edge_type_; }

  /**
   * @brief Gets the static (leakage) energy.
   * @return Static energy per time unit.
   */
  float staticEnergy() const { return static_energy_; }

  /**
   * @brief Gets the dynamic energy per transfer.
   * @return Dynamic energy cost.
   */
  float dynamicEnergy() const { return dynamic_energy_; }

  /**
   * @brief Checks if the interconnect can be power-gated.
   * @return True if gatable, false otherwise.
   */
  bool gatable() const { return gatable_; }

  /**
   * @brief Checks if staging is available at the destination.
   * @return True if data can be buffered, false otherwise.
   */
  bool staging() const { return staging_; }

  /**
   * @brief Gets the type of dependency edge to create after transfers.
   * @return SchedulingDependencyType value.
   */
  SchedulingDependencyType followingEdgeType() const { return following_edge_type_; }

  /**
   * @brief Sets the source resource pointer.
   * @param resource Pointer to the source ResourceNode.
   */
  void prev_resource(std::shared_ptr<ResourceNode> resource) { prev_resource_ = resource; }

  /**
   * @brief Sets the destination resource pointer.
   * @param resource Pointer to the destination ResourceNode.
   */
  void next_resource(std::shared_ptr<ResourceNode> resource) { next_resource_ = resource; }

  /**
   * @brief Gets the source resource pointer (mutable).
   * @return Reference to source ResourceNode pointer.
   */
  std::shared_ptr<ResourceNode>& prev_resource() { return prev_resource_; }

  /**
   * @brief Gets the destination resource pointer (mutable).
   * @return Reference to destination ResourceNode pointer.
   */
  std::shared_ptr<ResourceNode>& next_resource() { return next_resource_; }

  /**
   * @brief Sets the reverse direction edge for bidirectional interconnects.
   * @param reverse_edge Pointer to the reverse InterconnectEdge.
   */
  void reverse(std::shared_ptr<InterconnectEdge> reverse_edge) { reverse_ = reverse_edge; }

  /**
   * @brief Gets the reverse direction edge.
   * @return Pointer to reverse edge, or nullptr if unidirectional.
   */
  std::shared_ptr<InterconnectEdge> reverse() const { return reverse_; }

  /**
   * @brief Gets the occupancy intervals for scheduling.
   * @return Reference to the multiset of time intervals.
   */
  std::multiset<Interval>& occupancyIntervals() { return occupancy_intervals_; }

  /**
   * @brief Gets the performance report category.
   * @return Category string.
   */
  const std::string& reportCategory() const { return report_category_; }

  /**
   * @brief Finds the minimum common ancestor resource.
   *
   * Determines the lowest resource in the hierarchy that contains both
   * the source and destination of this interconnect. Used for routing
   * and latency accumulation decisions.
   *
   * Implementation in edge.cpp uses resource path comparison.
   *
   * @return Pointer to the spanning ResourceNode.
   */
  std::shared_ptr<ResourceNode> get_spanning_resource() const;

  /**
   * @brief Clears all occupancy intervals.
   *
   * Resets the interconnect to an unoccupied state. Called between
   * scheduling runs.
   */
  void reset_occupancy_intervals() { occupancy_intervals_.clear(); }

  /**
   * @brief Creates a clone with the same vertex descriptors.
   *
   * @return Shared pointer to the cloned InterconnectEdge.
   */
  virtual std::shared_ptr<InterconnectEdge> cloneResource() const;

  /**
   * @brief Creates a clone with new vertex descriptors.
   *
   * Used when cloning resources to update graph indices.
   *
   * @param global_src New source vertex descriptor.
   * @param global_trg New target vertex descriptor.
   * @return Shared pointer to the cloned InterconnectEdge.
   */
  virtual std::shared_ptr<InterconnectEdge> cloneResource(int global_src, int global_trg) const;

  /**
   * @brief Converts the interconnect to a string representation.
   *
   * Format: "source_path<name>target_path"
   * Example: "0.2.5<bus>0.2.7" for a bus from resource 0.2.5 to 0.2.7.
   *
   * Implementation in edge.cpp.
   *
   * @return String representation.
   */
  std::string to_string() const;

  /**
   * @brief Gets Graphviz attributes for visualization.
   *
   * Returns attributes for rendering this interconnect in a Graphviz graph:
   * - Style: filled (UNI/DUAL forward), dashed (BI), invis (reverse)
   * - Direction: forward (UNI) or none (BI/DUAL)
   * - Color: black (staging) or indianred1 (no staging)
   *
   * @return Map of attribute names to values.
   */
  std::map<std::string, std::string, std::less<>> graphAttributes() const {
    std::string style;
    if (interconnect_edge_type_ == InterconnectEdgeType::UNI || (interconnect_edge_type_ == InterconnectEdgeType::DUAL && src_ < trg_))
      style = "filled";
    else if (interconnect_edge_type_ == InterconnectEdgeType::BI && src_ < trg_)
      style = "dashed";
    else
      style = "invis";
    return {{"dir", interconnect_edge_type_ != InterconnectEdgeType::UNI ? "none" : "forward"},
            {"style", style},
            {"arrowsize", "0.5"},
            {"color", staging_ ? "black" : "indianred1"}};
  }
};

#endif