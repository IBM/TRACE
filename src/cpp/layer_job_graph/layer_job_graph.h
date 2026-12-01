/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file layer_job_graph.h
 * @brief Core graph structure for representing and executing neural network computations.
 *
 * This file defines the LayerJobGraph class, which is the central data structure in TRACE
 * for representing neural network computations as a directed acyclic graph (DAG). The graph
 * evolves through the compilation pipeline from high-level operations to hardware-executable jobs.
 *
 * Key responsibilities:
 * - Graph construction and manipulation (merge, topological sort)
 * - Execution of operations with PyTorch tensors
 * - Hardware mapping and placement
 * - Visualization (DOT format output)
 * - Serialization and deserialization
 *
 * @par Compilation Pipeline
 * The LayerJobGraph progresses through these phases:
 * 1. **Construction**: Created from PyTorch FX graph with VirtualNode vertices
 * 2. **Transformation**: Graph structure modified via isomorphisms
 * 3. **Mapping**: Operations assigned to hardware resources (map_jobs)
 * 4. **Lowering**: VirtualNodes converted to Jobs (lower_layers_to_jobs)
 * 5. **Placement**: Jobs assigned to specific hardware nodes (place_jobs)
 * 6. **Routing**: Data transfer paths determined (set_routing)
 * 7. **Scheduling**: Execution timeline computed
 * 8. **Execution**: Operations executed with actual data
 *
 * @see VirtualNode
 * @see Job
 * @see System
 */

#ifndef LAYER_JOB_GRAPH_H
#define LAYER_JOB_GRAPH_H

#include <ghl/cereal/forward_decl.h>
#include <memory>
#include "../layers/layer.h"
#include "../utils/forward_decl/pybind11.h"
#include "layer_job_graph_types.h"

class System;
class BaseNode;
class Coordinate2D;

/**
 * @enum archive_type
 * @brief Serialization format for graph persistence.
 */
enum class archive_type { BINARY, JSON };

/**
 * @enum MappingPreference
 * @brief Hardware preference hint for the mapping algorithm.
 *
 * This enum provides a simple way to bias the mapping decision toward
 * specific hardware types when multiple options are available.
 */
enum class MappingPreference {
  Analog = 0,   ///< Prefer analog/in-memory computing resources
  Digital = 1,  ///< Prefer digital computing resources
  Any = 2       ///< No preference, use optimal mapping
};

/**
 * @class LayerJobGraph
 * @brief Directed acyclic graph representing neural network computation and execution.
 *
 * LayerJobGraph extends the graph-hook-library's ExtendedGraph with domain-specific
 * functionality for neural network compilation and execution. It manages a bidirectional
 * graph where vertices are VirtualNodes (or Jobs after lowering) and edges are Dependencies.
 *
 * @par Example Usage
 * @code{.cpp}
 * // Create graph with system specification
 * auto system = std::make_shared<System>("system.yaml");
 * LayerJobGraph graph(system);
 *
 * // Add nodes and edges (typically done by FX graph converter)
 * // ...
 *
 * // Compile: map, lower, place, route
 * graph.map_jobs("mappings.yaml", MappingPreference::Any);
 * // Apply transformations...
 * graph.place_jobs("placement.yaml");
 * graph.set_routing("routing.yaml");
 *
 * // Execute with input tensors
 * py::dict inputs;
 * inputs["input"] = torch::randn({1, 784});
 * py::object output = graph.execute(**inputs);
 * @endcode
 *
 * @see LayerJobGraphType
 * @see VirtualNode
 * @see Job
 * @see System
 */
class LayerJobGraph : public LayerJobGraphType {
 public:
  using LayerJobGraphType::LayerJobGraphType;

  /// Vertex descriptor type for graph traversal
  using Vertex = LayerJobGraphType::VertexDescriptor;

  /// Edge descriptor type for graph traversal
  using Edge = LayerJobGraphType::EdgeDescriptor;

 private:
  /// Hardware system specification containing resources and operations
  std::shared_ptr<System> system_;

  /**
   * @brief Formats a property as HTML for DOT visualization.
   * @tparam T Type of the property value
   * @param name Property name to display
   * @param value Property value to display
   * @param newline Whether to append a line break (default: true)
   * @return HTML-formatted property string
   */
  template <typename T>
  std::string write_property(const std::string& name, T value, bool newline = true) const;

  /**
   * @brief Formats input arguments as HTML for DOT visualization.
   * @param arguments Map of argument names to argument objects
   * @return HTML-formatted arguments string
   */
  std::string write_input_arguments(const argumentMap& arguments) const;

  /**
   * @brief Formats vertex ID as HTML for DOT visualization.
   * @param id Vertex descriptor to format
   * @param close_property_tag Whether to close the HTML tag (default: true)
   * @return HTML-formatted vertex ID string
   */
  std::string write_vertex_id(Vertex id, bool close_property_tag = true) const;

 public:
  /**
   * @brief Constructs a LayerJobGraph from vertices and edges.
   *
   * @param layers Vector of vertex properties (VirtualNodes or Jobs)
   * @param layer_seds Vector of edge pairs defining graph connectivity
   * @param system Hardware system specification
   */
  LayerJobGraph(const std::vector<VertexType>& layers, const std::vector<VertexPairType>& layer_seds, const std::shared_ptr<System>& system)
      : LayerJobGraphType(ghl::construct_graph<VertexType, b::bidirectionalS, EdgeType>(layers, layer_seds)), system_(system) {};

  /**
   * @brief Constructs an empty LayerJobGraph.
   *
   * @param system Hardware system specification
   */
  explicit LayerJobGraph(const std::shared_ptr<System>& system) : LayerJobGraphType(), system_(system) {};

  /**
   * @brief Writes vertex properties in DOT format for visualization.
   *
   * Generates HTML-formatted labels for different vertex types:
   * - Job: Shows mapping, resource, timing, tensor sizes
   * - TransferJob: Includes source/sink resources and transfer details
   * - GlobalIOLayer: Shows I/O direction and tensor metadata
   * - VirtualNode: Shows operation name and arguments
   *
   * @param out Output stream to write to
   * @param v Vertex descriptor to write properties for
   */
  void vertex_property_writer(std::ostream& out, const Vertex& v) const final;

  /**
   * @brief Writes edge properties in DOT format for visualization.
   *
   * Colors edges based on scheduling dependency type:
   * - Blue: ATOMIC dependencies
   * - Green: SYNCHRONOUS dependencies
   * - Black: UNSPECIFIED dependencies
   *
   * @param out Output stream to write to
   * @param edge Edge descriptor to write properties for
   */
  void edge_property_writer(std::ostream& out, const Edge& edge) const final;

  /**
   * @brief Sorts graph topologically with critical path prioritization.
   *
   * Performs topological sort that prioritizes nodes on the longest path
   * from inputs to outputs (critical path). When multiple nodes have the
   * same critical path height, maintains "momentum" by preferring children
   * of the last scheduled node.
   *
   * This ordering improves scheduling quality by keeping related operations
   * together and prioritizing the critical path.
   *
   * @post Graph vertices are reordered; vertex IDs are updated to match new order
   */
  void topological_sort_longest_path();

  /**
   * @brief Merges another graph into this one for multi-tenant execution.
   *
   * Copies all vertices and edges from the source graph, remapping I/O nodes
   * with a subgraph prefix to enable independent execution of multiple models.
   *
   * @param g Source graph to merge
   * @param subgraph_count Unique identifier for this subgraph (used as prefix)
   *
   * @par Example
   * @code{.cpp}
   * LayerJobGraph combined(system);
   * combined.merge(model1_graph, 0);  // I/O nodes prefixed with "0#"
   * combined.merge(model2_graph, 1);  // I/O nodes prefixed with "1#"
   * // Can now execute both models independently
   * @endcode
   */
  void merge(LayerJobGraph const& g, unsigned int subgraph_count);

  /**
   * @brief Executes the graph with provided input tensors.
   *
   * Performs topological execution of all operations in the graph, propagating
   * data from inputs to outputs. Handles:
   * - Type casting (tensors, symbolic dimensions, optional values)
   * - Dynamic dimension resolution
   * - Output size validation
   * - Multi-output graphs
   *
   * @param kwargs Input tensors keyed by I/O node names
   * @return Single output tensor (if one output) or list of tensors (if multiple outputs)
   *
   * @throws errors::Runtime If output sizes don't match expected shapes
   * @throws errors::Verify If dynamic dimensions are inconsistent
   *
   * @par Example
   * @code{.python}
   * # Python usage
   * output = graph.execute(input=torch.randn(1, 784), mask=torch.ones(1, 784, dtype=torch.bool))
   * @endcode
   */
  py::object execute(const py::kwargs& kwargs);

  /**
   * @brief Executes only subgraphs matching the specified prefix (multi-tenant execution).
   *
   * Enables selective execution of merged graphs where multiple models coexist.
   * Only vertices whose I/O mapping names start with the given prefix are
   * considered for execution.
   *
   * This is used when multiple models are merged via LayerJobGraph::merge(),
   * where each model's I/O nodes are prefixed with a unique identifier
   * (e.g., "0#input", "1#input").
   *
   * @par Example
   * @code{.cpp}
   * // After merging two models with prefixes "0" and "1"
   * std::unordered_set<std::string> prefixes = {"0"};
   * py::dict inputs;
   * inputs["0#input"] = torch::randn({1, 784});
   * auto output = graph.execute_restricted(prefixes, **inputs);
   * // Only model 0 executes; model 1 is skipped
   * @endcode
   *
   * @note I don't know how accurate this description is, I've never used
   * this function.
   *
   * @see LayerJobGraph::merge()
   * @see execute_impl()
   */
  py::object execute_restricted(std::unordered_set<std::string> const& model_prefix, const py::kwargs& kwargs);

  /**
   * @brief Maps operations to hardware implementors with preference-based selection.
   *
   * Iterates through all VirtualNodes in the graph and assigns each to a hardware
   * implementor from the system specification. The algorithm:
   * 1. Looks up which implementor type can execute the operation (e.g., "vmm", "alu")
   * 2. Finds all hardware implementors of that type (e.g., "tile_vmm", "analog_vmm")
   * 3. Selects one based on the preference hint (analog/digital) or uses the first if Any
   * 4. Skips operations already mapped or marked as "dont_map"
   * 5. Writes results to YAML with alternative options as comments
   *
   * @param output_filename Path to write mapping results (YAML format)
   * @param pref Hardware preference hint (Analog, Digital, or Any)
   *
   * @post Each VirtualNode has an assigned hardware implementor name
   * @post Mapping results written to output file in format: `<vertex_id>: {mapped_op: <name>, name: <op_name>}`
   *
   * @throws errors::IO If output file cannot be opened
   * @throws errors::Runtime If a node has no operation name
   * @throws errors::Key If a pre-specified mapping is not found in possible implementors
   *
   * @par YAML Output Format
   * @code{.yaml}
   * 0:
   *   mapped_op: tile_vmm # [tile_vmm, analog_vmm, ]
   *   name: aten::mm
   * 1:
   *   mapped_op: alu_add
   *   name: aten::add
   * @endcode
   *
   * @see MappingPreference
   * @see take_mapping_decision()
   */
  void map_jobs(const std::string& output_filename, MappingPreference pref);

  /**
   * @brief Generates a placement YAML file showing current job-to-resource assignments.
   *
   * Writes a YAML file listing all Job vertices with their current placement state:
   * - Operation name (mapped_op)
   * - Hardware implementor (mapping)
   * - Assigned resource path (resource, or "none" if unplaced)
   *
   * This file can be edited manually and loaded back with set_placement().
   *
   * @param filename Path to write placement YAML
   *
   * @par YAML Output Format
   * @code{.yaml}
   * 0:
   *   mapped_op: aten::mm
   *   mapping: tile_vmm
   *   resource: node0.mvm_cluster.tile_vmm
   * 1:
   *   mapped_op: aten::add
   *   mapping: alu_add
   *   resource: none
   * @endcode
   */
  void generate_placement_yaml(const std::string& filename) const;

  /**
   * @brief Places jobs on hardware nodes using proximity-based greedy allocation.
   *
   * Performs topological placement traversal starting from root vertices:
   * 1. Initializes root vertices with no reference resource (-1)
   * 2. For each vertex in topological order:
   *    - If already placed, uses its resource as reference for children
   *    - Otherwise, allocates nearest available resource via ResourceManager
   * 3. Propagates resource proximity to child vertices
   * 4. Generates placement YAML showing final assignments
   *
   * The ResourceManager maintains a distance matrix between all resources and
   * allocates based on minimum distance to the reference resource, ensuring
   * data locality.
   *
   * @param yaml_filename Path to write final placement YAML
   *
   * @pre Jobs must be mapped (map_jobs called)
   * @pre ResourceManager must be initialized
   * @post Each Job bound to a specific hardware resource
   * @post Placement YAML generated at yaml_filename
   *
   * @see ResourceManager::allocateResource()
   * @see generate_placement_yaml()
   */
  void place_jobs(const std::string& yaml_filename);

  /**
   * @brief Loads job placement from a YAML file.
   *
   * Reads job-to-resource assignments from a YAML file and binds each job to
   * its specified hardware resource. The YAML format matches that produced by
   * generate_placement_yaml().
   *
   * @param filename Path to placement YAML file
   *
   * @throws errors::IO If file cannot be opened
   *
   * @par Expected YAML Format
   * @code{.yaml}
   * <vertex_id>:
   *   mapped_op: <operation_name>
   *   mapping: <implementor_name>
   *   resource: <resource_path>
   * @endcode
   *
   * @see generate_placement_yaml()
   */
  void set_placement(const std::string& filename) const;

  /**
   * @brief Assigns interconnect paths to transfer jobs from a routing YAML file.
   *
   * Reads routing specifications and assigns interconnect edge sequences to
   * TransferJob vertices. Each transfer job gets an ordered list of interconnect
   * resources defining the path from source to sink.
   *
   * @param filename Path to routing YAML file
   *
   * @throws errors::IO If file cannot be opened
   *
   * @pre Jobs must be placed (place_jobs or set_placement called)
   * @pre Transfer jobs must exist in the graph
   * @post Each TransferJob has assigned interconnect resources
   *
   * @par Expected YAML Format
   * @code{.yaml}
   * <transfer_job_id>:
   * - <interconnect_edge_id_1>
   * - <interconnect_edge_id_2>
   * - ...
   * @endcode
   *
   * @see TransferJob::interconnectResources()
   */
  void set_routing(const std::string& filename) const;

  /**
   * @brief Gets the hardware system specification.
   * @return Shared pointer to the System object
   */
  std::shared_ptr<System> system() const { return system_; }

  /**
   * @brief Serializes the graph to a file.
   *
   * Saves the graph structure (vertices and edges) to disk for later loading.
   * The system specification is not serialized.
   *
   * @param path Output file path
   * @param type Serialization format (default: JSON)
   *
   * @throws errors::IO If archive type is unsupported
   */
  void save_graph(const std::string& path, archive_type type = archive_type::JSON);

  /**
   * @brief Deserializes a graph from a file.
   *
   * Loads graph structure from disk. The system specification must be
   * set separately.
   *
   * @param path Input file path
   * @param type Serialization format (default: JSON)
   *
   * @throws errors::IO If archive type is unsupported or file is invalid
   */
  void load_graph(const std::string& path, archive_type type = archive_type::JSON);
};

#endif