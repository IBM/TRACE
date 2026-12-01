/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file resource_node.h
 * @brief Hierarchical hardware resource node definitions.
 *
 * This file defines the ResourceNode class hierarchy which represents the hardware
 * system as a tree of resources. ResourceNodes can contain subresources (vertices),
 * interconnections (edges), and supported operations (ops). The hierarchy supports
 * arbitrary nesting levels to model complex hardware architectures.
 *
 * @see System
 * @see InterconnectEdge
 * @see Op
 */

#ifndef SYSTEM_RESOURCE_NODE_H
#define SYSTEM_RESOURCE_NODE_H

#include <ghl/cereal/forward_decl.h>
#include <map>
#include <set>
#include <vector>
#include "../utils/forward_decl/boost.h"
#include "edge.h"

/**
 * @class Coordinate2D
 * @brief Represents a 2D coordinate in the hardware resource graph.
 *
 * Coordinate2D is used to position resources in a 2D grid layout within the
 * system graph. Resources at the same hierarchical level can be arranged in
 * a 2D array using these coordinates.
 *
 * The class supports comparison operations and string conversion for debugging
 * and visualization purposes.
 */
class Coordinate2D {
  int x_ = -1;  ///< X-coordinate in the 2D grid
  int y_ = -1;  ///< Y-coordinate in the 2D grid
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Default constructor initializing coordinates to (-1, -1).
   */
  Coordinate2D() = default;

  /**
   * @brief Constructs a Coordinate2D with specified x and y values.
   *
   * @param x The x-coordinate in the grid.
   * @param y The y-coordinate in the grid.
   */
  Coordinate2D(int x, int y) : x_(x), y_(y) {}

  /**
   * @brief Constructs a Coordinate2D from a pair of integers.
   *
   * @param xy A pair where first is x-coordinate and second is y-coordinate.
   */
  explicit Coordinate2D(std::pair<int, int> xy) : x_(xy.first), y_(xy.second) {}

  /**
   * @brief Gets the x-coordinate.
   *
   * @return The x-coordinate value.
   */
  int x() const { return x_; }

  /**
   * @brief Gets the y-coordinate.
   *
   * @return The y-coordinate value.
   */
  int y() const { return y_; }

  /**
   * @brief Three-way comparison operator for ordering coordinates.
   *
   * Enables lexicographic comparison: first by x, then by y.
   * Allows use in ordered containers like std::map.
   *
   * @param other The coordinate to compare with.
   * @return Ordering result (less, equal, or greater).
   */
  auto operator<=>(const Coordinate2D& other) const = default;

  /**
   * @brief Converts the coordinate to a string representation.
   *
   * Format: "x,y" (e.g., "3,5" for coordinate (3,5)).
   * Implementation in resource_node.cpp.
   *
   * @return String representation of the coordinate.
   */
  explicit operator std::string() const;
};

class Op;
class ResourceNode;

/// Pair of coordinates representing source and target positions for an edge
using PairOfCoords = std::pair<Coordinate2D, Coordinate2D>;

/// Map of coordinates to ResourceNode pointers, representing subresources in a 2D layout
using VertexMap = std::vector<std::pair<Coordinate2D, std::shared_ptr<ResourceNode>>>;

/// List of edges connecting subresources, each edge maps coordinate pairs to InterconnectEdge
using EdgeList = std::vector<std::pair<PairOfCoords, std::shared_ptr<const InterconnectEdge>>>;

/// Boost graph type for representing the hierarchical resource structure
using ResourceExtendedSubGraph = ghl::ExtendedSubGraph<std::shared_ptr<ResourceNode>, b::bidirectionalS, std::shared_ptr<InterconnectEdge>>;

/**
 * @class ResourceNode
 * @brief Base class for hierarchical hardware resources in the system.
 *
 * ResourceNode represents a hardware resource that can contain subresources,
 * interconnections, and supported operations. Resources form a tree hierarchy
 * where each node can have:
 * - Child resources (vertices_) arranged in a 2D grid
 * - Interconnections (edges_) between child resources
 * - Supported operations (ops_) that can execute on this resource
 *
 * The class supports:
 * - Hierarchical nesting of arbitrary depth
 * - 2D spatial layout of subresources
 * - Occupancy tracking for contention-aware scheduling
 * - Custom latency accumulation strategies
 * - Graph-based representation for visualization and analysis
 *
 * @par Example Hierarchy
 * A chip might contain multiple cores, each core contains compute units,
 * and each compute unit contains ALUs and memory. This hierarchy is
 * represented as nested ResourceNodes.
 *
 * @see System
 * @see InterconnectEdge
 * @see Op
 */
class ResourceNode : public ghl::BaseNode {

  /**
   * @brief Name of the resource as specified in system YAML.
   *
   * Used for identification and lookup. Names should be unique within
   * a parent's children but can repeat across different parents.
   */
  std::string name_;

  /**
   * @brief Global 2D coordinate in the flattened system graph.
   *
   * After graph construction, each resource receives a global coordinate
   * that positions it in the complete system visualization.
   */
  Coordinate2D coord_;

  /**
   * @brief Subresources of this node arranged in a 2D grid.
   *
   * Maps local 2D coordinates to child ResourceNode pointers. Enables
   * hierarchical nesting where each resource can contain an array of
   * subresources. Empty if this is a leaf resource.
   */
  VertexMap vertices_;

  /**
   * @brief Interconnections between subresources.
   *
   * Defines connectivity between child resources using coordinate pairs
   * (source, target) mapped to InterconnectEdge specifications. These
   * edges are incorporated into the resource graph during construction.
   */
  EdgeList edges_;

  /**
   * @brief Boost graph representation of this resource's substructure.
   *
   * Contains all subresources as vertices and their interconnections as
   * edges. Built by build_graph() and used for visualization, analysis,
   * and routing. Nullptr for leaf resources.
   */
  std::shared_ptr<ResourceExtendedSubGraph> graph_;

  /**
   * @brief Parent resource in the hierarchy.
   *
   * Points to the containing resource. Nullptr for the root system node.
   * Used to traverse up the hierarchy and construct resource paths.
   */
  std::shared_ptr<ResourceNode> parent_ = nullptr;

  /**
   * @brief Number of parallel channels for this resource.
   *
   * When > 1, multiple jobs can use this resource simultaneously.
   * Defaults to 1 (single-channel operation).
   */
  uint64_t channels_;

  /**
   * @brief Strategy for accumulating interconnect latencies.
   *
   * Defines how to combine latencies of multiple interconnects under this
   * resource's span. Common values:
   * - "sum": Add all latencies (default for sequential hops)
   * - "max": Take maximum latency (for parallel/mesh interconnects)
   * - Python code: Custom accumulation function
   *
   * Example: A mesh interconnect might use "max" because all hops occur
   * in parallel, while a topology with sequential transfers uses "sum".
   */
  std::string latency_lambda_ = "sum";

  /**
   * @brief Operations supported by this resource.
   *
   * List of Op objects that can execute on this resource. During mapping,
   * jobs are assigned to resource flavors that support their required operations.
   * During placement, jobs are assigned to specific resources in the system.
   * Empty for pure interconnect/container resources.
   */
  std::vector<std::shared_ptr<Op>> ops_ = {};

  /**
   * @brief Time intervals when this resource is occupied.
   *
   * Tracks [start, end) intervals during which jobs are using this resource.
   * Used for contention-aware scheduling to avoid resource conflicts.
   * Cleared between scheduling runs.
   */
  std::multiset<Interval> occupancy_intervals_;

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs a ResourceNode with full specification.
   *
   * This is the primary constructor used when building the system from YAML.
   * It creates the resource with all its subresources, interconnections, and
   * supported operations, then builds the internal graph representation.
   *
   * @param name Resource name from YAML.
   * @param vertices Subresources arranged in 2D coordinates.
   * @param edges Interconnections between subresources.
   * @param ops Operations supported by this resource.
   * @param channels Number of parallel channels (default: 1).
   * @param latency_lambda Latency accumulation strategy (default: "sum").
   */
  ResourceNode(const std::string& name, const VertexMap& vertices, const EdgeList& edges, const std::vector<std::shared_ptr<Op>>& ops,
               int channels, const std::string& latency_lambda = "sum")
      : BaseNode(INT_MIN),
        name_(name),
        vertices_(vertices),
        edges_(edges),
        ops_(ops),
        channels_(static_cast<uint64_t>(channels)),
        latency_lambda_(latency_lambda) {
    coord_ = Coordinate2D(0, 0);
    graph_ = std::make_shared<ResourceExtendedSubGraph>();
    build_graph(false);
  }

  /**
   * @brief Constructs a minimal ResourceNode with only a name.
   *
   * Used for creating simple leaf resources or as a base for further
   * configuration. The resource will have no subresources or operations.
   *
   * @param name Resource name (default: empty string).
   */
  ResourceNode(const std::string& name = "") : BaseNode(INT_MIN), name_(name) {}

  /**
   * @brief Copy constructor with operation cloning.
   *
   * Creates a deep copy of the resource, recursively cloning all subresources
   * and edges. Operations are provided separately to allow customization.
   * Used internally by cloneResource().
   *
   * @param other The ResourceNode to copy.
   * @param cloned_ops Cloned operations for the new resource.
   */
  ResourceNode(const ResourceNode& other, const std::vector<std::shared_ptr<Op>>& cloned_ops)
      : BaseNode(INT_MIN),
        name_(other.name_),
        coord_(other.coord_),
        ops_(cloned_ops),
        channels_(other.channels_),
        latency_lambda_(other.latency_lambda_) {

    for (auto& [coordinate, node] : other.vertices_)
      vertices_.push_back(std::make_pair<const Coordinate2D&, std::shared_ptr<ResourceNode>>(coordinate, node->cloneResource()));

    for (auto& p : other.edges_) {
      PairOfCoords coord_pair = p.first;
      auto edge = p.second;
      auto cloned_edge = edge->cloneResource();
      std::pair<PairOfCoords, std::shared_ptr<InterconnectEdge>> compound_edge = {coord_pair, cloned_edge};
      edges_.push_back(compound_edge);
    }
    graph_ = std::make_shared<ResourceExtendedSubGraph>();
    build_graph(true);
  }

  /**
   * @brief Clears all occupancy intervals.
   *
   * Resets the resource to an unoccupied state. Called between scheduling
   * runs to prepare for a new schedule.
   */
  void reset_occupancy_intervals() { occupancy_intervals_.clear(); }

  /**
   * @brief Creates a deep clone of this resource.
   *
   * Recursively clones all subresources, edges, and operations. Parent
   * pointers are updated to maintain the hierarchy. Used when creating
   * multiple instances of a resource template.
   *
   * @return Shared pointer to the cloned ResourceNode.
   */
  virtual std::shared_ptr<ResourceNode> cloneResource() const;

  /**
   * @brief Gets the resource name.
   *
   * @param unique If true, appends the resource ID to make the name unique.
   * @return Resource name, optionally with ID suffix.
   */
  std::string name(bool unique = false) const { return (!unique) ? name_ : std::format("{}_{}", name_, id()); }

  /**
   * @brief Gets the global coordinate in the system graph.
   *
   * @return The 2D coordinate assigned during graph construction.
   */
  Coordinate2D coord() const { return coord_; }

  /**
   * @brief Sets the global coordinate.
   *
   * @param coord New coordinate value.
   */
  void coord(Coordinate2D coord) { coord_ = coord; }

  /**
   * @brief Gets the subresources with their local coordinates.
   *
   * @return Vector of (coordinate, ResourceNode) pairs.
   */
  const VertexMap& vertices() const { return vertices_; }

  /**
   * @brief Gets the interconnections between subresources.
   *
   * @return Vector of (coordinate_pair, InterconnectEdge) pairs.
   */
  const EdgeList& edges() const { return edges_; }

  /**
   * @brief Gets the parent resource.
   *
   * @return Const reference to parent pointer (nullptr for root).
   */
  const std::shared_ptr<ResourceNode>& parent() const { return parent_; }

  /**
   * @brief Sets the parent resource.
   *
   * @param parent Pointer to the parent ResourceNode.
   */
  void parent(const std::shared_ptr<ResourceNode>& parent) { parent_ = parent; }

  /**
   * @brief Gets the operations supported by this resource.
   *
   * @return Const reference to the vector of Op pointers.
   */
  const std::vector<std::shared_ptr<Op>>& ops() const { return ops_; }

  /**
   * @brief Gets the number of parallel channels.
   *
   * @return Channel count.
   */
  uint64_t channels() const { return channels_; }

  /**
   * @brief Sets the number of parallel channels.
   *
   * @param channels New channel count.
   */
  void channels(uint64_t channels) { channels_ = channels; }

  /**
   * @brief Gets the occupancy intervals for scheduling.
   *
   * @return Reference to the multiset of time intervals.
   */
  std::multiset<Interval>& occupancyIntervals() { return occupancy_intervals_; }

  /**
   * @brief Gets the resource graph representation.
   *
   * @return Shared pointer to the Boost graph structure.
   */
  const std::shared_ptr<ResourceExtendedSubGraph>& graph() const { return graph_; }

  /**
   * @brief Gets the hierarchical name path.
   *
   * Constructs a dot-separated path of ancestor names leading to this resource.
   * Example: "chip.core_0.alu_2" for an ALU in core 0 of a chip.
   *
   * @return Hierarchical name string.
   */
  std::string getResourceName() const;

  /**
   * @brief Gets the hierarchical ID path.
   *
   * Constructs a dot-separated path of ancestor IDs leading to this resource.
   * Example: "0.3.7" for resource with ID 7 in parent 3 in root 0.
   *
   * @return Hierarchical ID path string.
   */
  std::string getResourcePath() const;

  /**
   * @brief Finds a subresource by hierarchical name path.
   *
   * Searches recursively through the resource hierarchy using a vector of
   * name identifiers. The first identifier must match this resource's name.
   *
   * @param identifiers Vector of resource names forming the path.
   * @return Const pointer to the found resource, or nullptr if not found.
   errors::Runtime If path is invalid.
   */
  std::shared_ptr<const ResourceNode> getResourceNode(const std::vector<std::string>& identifiers) const;

  /**
   * @brief Finds a subresource by hierarchical ID path.
   *
   * Searches recursively through the resource hierarchy using a vector of
   * ID strings. The first identifier must match this resource's ID.
   *
   * @param identifiers Vector of resource IDs (as strings) forming the path.
   * @return Pointer to the found resource, or nullptr if not found.
   errors::Runtime If path is invalid.
   */
  std::shared_ptr<ResourceNode> getResourceNodeById(const std::vector<std::string>& identifiers);

  /**
   * @brief Constructs the internal graph representation.
   *
   * Builds a Boost graph from the vertices and edges, computing global
   * coordinates for all subresources. Handles arbitrary nesting depth.
   *
   * @param clone If true, skips subresource global
   * coordinate recalculation (for cloned resources).
   */
  void build_graph(bool clone) const;

  /**
   * @brief Converts the resource to a string representation.
   *
   * Format: "name_id" (e.g., "core_3" for core with ID 3).
   *
   * @return String representation.
   */
  std::string to_string() const { return name_ + "_" + std::to_string(id()); }

  /**
   * @brief Accumulates transfer latencies using the configured strategy.
   *
   * Applies the latency_lambda_ strategy to combine multiple interconnect
   * latencies. Supports "sum", "max", or custom Python functions.
   *
   * @param latencies Vector of individual interconnect latencies.
   * @return Accumulated total latency.
   */
  latency_t accumulate_transfer_latency(const std::vector<latency_t>& latencies) const;

  /**
   * @brief Checks if the resource is occupied at a specific time.
   *
   * Searches the occupancy intervals to determine if any job is using
   * this resource at the given time point.
   *
   * @param time The time point to check.
   * @return True if occupied, false otherwise.
   */
  bool is_occupied_at(latency_t time) const;

  /**
   * @brief Checks if an operation is supported by this resource.
   *
   * Searches the ops_ vector for an operation with the given name.
   *
   * @param op_name Name of the operation to check.
   * @return Pointer to the Op if supported, nullptr otherwise.
   */
  std::shared_ptr<Op> checkOpSupported(const std::string& op_name) const;

  /**
   * @brief Gets Graphviz attributes for visualization.
   *
   * Returns attributes for rendering this resource in a Graphviz graph.
   *
   * @return Map of attribute names to values.
   */
  std::map<std::string, std::string, std::less<>> graphAttributes() const {
    return {{"label", name_ + "_" + std::to_string(id())}, {"shape", "rectangle"}, {"pos", std::string(coord_) + "!"}};
  }

  /**
   * @brief Verifies the resource node and all its child nodes.
   *
   * Recursively verifies all child resource nodes in the hierarchy by calling
   * verify() on each node in the vertices_ map. This ensures the entire resource
   * tree is validated.
   */
  virtual void verify() const;
};

class Interval;
class Job;

/**
 * @class StatefulResourceNode
 * @brief Resource node with execution state and latency characteristics.
 *
 * StatefulResourceNode extends ResourceNode to add execution-related properties:
 * operation type, base latency, and dynamic latency calculation. This class
 * serves as the base for Op, which represents concrete hardware execution units.
 *
 * The class supports both fixed latency (base_latency_) and dynamic latency
 * calculation via Python lambda functions (latency_lambda_). Dynamic latency
 * is useful when execution time depends on job characteristics like tensor size.
 *
 * @note This class is primarily used as a base for Op. The inheritance from
 *       ResourceNode may be reconsidered in future refactoring since Ops are
 *       no longer part of the system graph structure.
 *
 * @see Op
 * @see ResourceNode
 * @see Job
 */
class StatefulResourceNode : public ResourceNode {
  using ResourceNode::ResourceNode;

  std::string type_ = "";            ///< Operation type (e.g., "add", "matmul", "relu")
  latency_t base_latency_ = -1;      ///< Fixed execution latency in cycles
  std::string latency_lambda_ = "";  ///< Python code for dynamic latency calculation
  std::map<std::shared_ptr<const Job>, latency_t> job_latencies_;

 public:
  /**
   * @brief Constructs a StatefulResourceNode with full specification.
   *
   * @param name Resource name.
   * @param type Operation type identifier.
   * @param base_latency Fixed execution latency in cycles.
   * @param latency_lambda Python code for dynamic latency (optional).
   */
  StatefulResourceNode(const std::string& name = "", const std::string& type = "", latency_t base_latency = -1,
                       std::string latency_lambda = "")
      : ResourceNode(name), type_(type), base_latency_(base_latency), latency_lambda_(latency_lambda) {}

  /**
   * @brief Constructs a StatefulResourceNode with name and type only.
   *
   * Latency must be set separately or will use default value.
   *
   * @param name Resource name.
   * @param type Operation type identifier.
   */
  StatefulResourceNode(const std::string& name = "", const std::string& type = "") : ResourceNode(name), type_(type) {}

  /**
   * @brief Gets the operation type.
   *
   * @return Type identifier string (e.g., "add", "matmul").
   */
  const std::string& type() const { return type_; }

  /**
   * @brief Gets the base (fixed) latency.
   *
   * @return Latency in cycles, or -1 if not set.
   */
  latency_t baseLatency() const { return base_latency_; }

  /**
   * @brief Calculates the execution latency for a specific job.
   *
   * If latency_lambda_ is empty, returns base_latency_. Otherwise, executes
   * the Python lambda function with the job and resource as context to compute
   * a dynamic latency based on job characteristics.
   *
   * The Python lambda has access to:
   * - `job`: The Job object being scheduled
   * - `resource`: This StatefulResourceNode
   * - Must set `result` variable with the computed latency
   *
   * @param job The job to calculate latency for (optional).
   * @return Computed latency in cycles.
   * @throws pybind11::error_already_set If Python execution fails.
   * @throws errors::Key if latency lambda doesn't set result.
   */
  latency_t latency(const std::shared_ptr<const Job>& job = nullptr);

  /**
   * @brief Gets the latency lambda code.
   *
   * @return Python code string, or empty if using fixed latency.
   */
  const std::string& latencyLambda() const { return latency_lambda_; }

  /**
   * @brief Verifies the stateful resource node configuration.
   *
   * Checks that base_latency >= 0. Called during system initialization
   * to catch configuration errors early.
   *
   errors::Runtime If base_latency is negative.
   */
  void verify() const override;
};

/// Convenience alias for ResourceNode shared pointer
using ResourcePtr = std::shared_ptr<ResourceNode>;

#endif