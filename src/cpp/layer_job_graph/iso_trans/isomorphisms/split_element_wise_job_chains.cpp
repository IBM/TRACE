/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_element_wise_job_chains.cpp
 * @brief Isomorphism for splitting chains of element-wise jobs exceeding hardware width.
 *
 * This file implements an isomorphism that identifies and splits connected chains
 * of element-wise operations (e.g., add→mul→add) when their tensor sizes exceed
 * hardware width constraints. Unlike split_element_wise_jobs.cpp which handles
 * single jobs, this handles entire chains of connected jobs.
 *
 * The transformation process:
 * 1. Discovers edge-connected pairs of jobs with matching mappings
 * 2. Uses DFS to group pairs into complete chains
 * 3. Splits each chain into multiple parallel chains
 * 4. Adds concat and reshape operations to combine results
 * 5. Broadcasts inputs to all parallel chains
 *
 * @note This isomorphism has not been used recently and may be outdated.
 * @see split_element_wise_jobs.cpp
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <boost/bimap.hpp>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../edge.h"
#include "common/broadcast_concat.h"
#include "register_isomorphism.h"

/**
 * @class SplitElementWiseJobChainsIsomorphism
 * @brief Isomorphism that splits chains of element-wise jobs exceeding hardware width.
 *
 * This isomorphism extends the single-job splitting logic to handle connected
 * chains of element-wise operations. It discovers chains using DFS traversal,
 * then splits each chain into multiple parallel chains that process smaller
 * tensor slices.
 *
 * The key difference from single-job splitting is that entire chains are
 * replicated, maintaining the internal chain structure while splitting the
 * data flow across multiple parallel instances.
 *
 * @par Example
 * A chain [add→mul→relu] with tensor size [1024] on hardware with width 256:
 * - Splits into 4 parallel chains, each processing [256] elements
 * - Each chain maintains the add→mul→relu structure
 * - Results are concatenated and reshaped to [1024]
 * - Inputs are broadcast to all 4 chains
 */
class SplitElementWiseJobChainsIsomorphism : public IsomorphismType {
  /**
   * @brief List of job mapping names to match for chain discovery.
   *
   * Jobs with mappings in this list are candidates for chain formation
   * (e.g., ["alu_add", "alu_mul"]).
   */
  std::vector<std::string> job_mappings_;

  /**
   * @brief Maps original chain vertices to their cloned instances.
   *
   * Used during graph construction to track which cloned vertices correspond
   * to each original vertex in the chain. This mapping is later used to update
   * the isomorphism for proper edge reconnection.
   */
  std::map<VertexDescriptor, std::vector<VertexDescriptor>> original_vertex_to_cloned_vertices_;

 public:
  /**
   * @class custom_dfs_visitor
   * @brief DFS visitor for discovering connected chains of jobs.
   *
   * This visitor collects vertices during depth-first traversal while
   * avoiding duplicates across multiple DFS runs. It maintains a global
   * "matched" list to ensure each vertex is only included in one chain.
   */
  class custom_dfs_visitor : public boost::default_dfs_visitor {
   public:
    /**
     * @brief Reference to the current chain's vertex list.
     *
     * Vertices discovered in this DFS run are appended here.
     */
    std::vector<VertexDescriptor>& vertices_;

    /**
     * @brief Reference to the global matched vertex list.
     *
     * Tracks all vertices that have been assigned to any chain,
     * preventing duplicates across multiple DFS runs.
     */
    std::vector<VertexDescriptor>& matched_;

    /**
     * @brief Constructs the DFS visitor.
     *
     * @param vertices Reference to store discovered vertices for this chain.
     * @param matched Reference to global list of already-matched vertices.
     */
    custom_dfs_visitor(std::vector<VertexDescriptor>& vertices, std::vector<VertexDescriptor>& matched)
        : vertices_(vertices), matched_(matched) {}

    /**
     * @brief Called when a vertex is first discovered during DFS.
     *
     * Adds the vertex to the current chain if it hasn't been matched yet,
     * and marks it as matched to prevent inclusion in other chains.
     *
     * @param v The discovered vertex.
     */
    void discover_vertex(VertexDescriptor v, const BaseLayerJobGraphType&) {
      if (std::ranges::find(matched_, v) == matched_.end()) {
        vertices_.push_back(v);
        matched_.push_back(v);
      }
    }
  };

  /**
   * @brief Constructs the split element-wise job chains isomorphism.
   *
   * @param input_graph Pattern graph for matching (two connected vertices).
   * @param job_mappings List of job mapping names to match for chain formation.
   */
  SplitElementWiseJobChainsIsomorphism(const BaseLayerJobGraphType& input_graph, const std::vector<std::string>& job_mappings)
      : IsomorphismType(input_graph), job_mappings_(job_mappings) {};

  /**
   * @brief Discovers chains of connected element-wise jobs using DFS.
   *
   * This method overrides the base discover() to implement chain discovery:
   * 1. Calls base discover() to find all edge-connected job pairs
   * 2. Builds an intermediate graph from discovered pairs
   * 3. Uses DFS from each root (in-degree 0) to find complete chains
   * 4. Returns isomorphisms representing complete chains
   *
   * @param sg Pattern graph (two connected vertices).
   * @param g Target graph to search for chains.
   * @param first If true, stop after finding first chain (unused in this implementation).
   * @param nonoverlapping If true, ensure chains don't share vertices.
   * @param use_vf3 Whether to use VF3 (true) or VF2 (false) for base discovery.
   * @param is_isomorphism_valid_ Optional custom validation function.
   * @param specialize_isomorphism_ Optional custom specialization function.
   * @return Vector of isomorphisms, each representing a complete chain.
   *
   * @note The intermediate graph (ig) is built from discovered pairs and used
   *       only for DFS traversal to identify chains.
   * @note Definitely not sure about this function. It is probably very overcomplicated, and
   * expansion of job chains should be done with specialize_isomorphism rather than overriding
   * discover.
   */
  std::vector<IsoMap> discover(BaseLayerJobGraphType& sg, const BaseLayerJobGraphType& g, bool first, bool nonoverlapping, bool use_vf3,
                               IsIsomorphismValidFunction is_isomorphism_valid_,  // NOSONAR
                               SpecializeIsoFunction specialize_isomorphism_) {   // NOSONAR
    std::vector<IsoMap> isomorphisms =
        IsomorphismType::discover(sg, g, first, nonoverlapping, use_vf3, is_isomorphism_valid_, specialize_isomorphism_);
    std::vector<IsoMap> replacement_isomorphisms;
    BaseLayerJobGraphType ig;  // Use the DFS algorithm to find element_wise_chains of jobs.
    boost::bimap<VertexDescriptor, VertexDescriptor> vertex_map;
    for (const auto& isomorphism : isomorphisms) {
      VertexDescriptor v0 = isomorphism.at(0)[0];
      VertexDescriptor v1 = isomorphism.at(1)[0];
      if (vertex_map.left.find(v0) == vertex_map.left.end()) {
        vertex_map.insert(boost::bimap<VertexDescriptor, VertexDescriptor>::value_type(v0, boost::add_vertex(g[v0], ig)));
      }
      if (vertex_map.left.find(v1) == vertex_map.left.end()) {
        vertex_map.insert(boost::bimap<VertexDescriptor, VertexDescriptor>::value_type(v1, boost::add_vertex(g[v1], ig)));
      }
      boost::add_edge(vertex_map.left.at(v0), vertex_map.left.at(v1), ig);
    }
    std::vector<VertexDescriptor> matched;
    for (VertexDescriptor v : boost::make_iterator_range(boost::vertices(ig))) {
      if (boost::in_degree(v, ig) == 0) {
        std::vector<VertexDescriptor> vertices_ = {};
        custom_dfs_visitor vis(vertices_, matched);
        std::vector<boost::default_color_type> color_map(boost::num_vertices(ig));
        boost::depth_first_visit(ig, v, vis,
                                 boost::make_iterator_property_map(color_map.begin(), boost::get(boost::vertex_index, ig), color_map[0]));
        IsoMap replacement_isomorphism;
        size_t i = 0;
        for (auto chain_v : vertices_) {
          replacement_isomorphism[i].push_back(vertex_map.right.at(chain_v));
          i++;
        }
        replacement_isomorphisms.push_back(replacement_isomorphism);
      }
    }
    return replacement_isomorphisms;
  }

  /**
   * @brief Defines edge matching criteria for chain discovery.
   *
   * Matches edges where both the source and target jobs have mappings in the
   * job_mappings_ list. This ensures that only edges connecting element-wise
   * jobs of the target types are considered for chain formation.
   *
   * @return Edge comparison function that checks both endpoint job mappings.
   */
  EdgeCompFunction edge_comp_function() {
    return [this](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const EdgeDescriptor, const EdgeDescriptor e2) {
      auto job_1 = std::dynamic_pointer_cast<Job>(G2[b::source(e2, G2)]);
      auto job_2 = std::dynamic_pointer_cast<Job>(G2[b::target(e2, G2)]);
      if (job_1 == nullptr || job_2 == nullptr) {
        return false;
      }
      // Return true if source and target job mappings are found in job_mappings_
      return std::ranges::find(job_mappings_, job_1->mapping()) != job_mappings_.end() &&
             std::ranges::find(job_mappings_, job_2->mapping()) != job_mappings_.end();
    };
  }

  /**
   * @brief Validates that the matched chain requires splitting.
   *
   * Checks two conditions:
   * 1. All jobs in the chain have the same hardware width
   * 2. The tensor size exceeds the hardware width (splitting needed)
   *
   * @param graph The graph containing the matched chain.
   * @param isomorphism The discovered chain isomorphism.
   * @return true if chain needs splitting, false otherwise.
   *
   * @note LIMITATION: Cannot handle chains where jobs have different widths.
   */
  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    int previous_width = -1;
    int i = 0;
    auto first_job = std::dynamic_pointer_cast<Job>(graph[isomorphism.at(0)[0]]);
    int width = static_cast<int>(first_job->width());
    TensorSize tensor_size = first_job->tensorSizes(0);
    int tensor_size_prod = 1;
    for (auto dim_size : tensor_size) {
      tensor_size_prod = tensor_size_prod * static_cast<int>(dim_size);
    }
    for (auto [first, second] : isomorphism) {
      width = static_cast<int>(std::dynamic_pointer_cast<Job>(graph[second[0]])->width());
      if (i > 0 && width != previous_width)
        throw errors::NotImplemented("Logic to be implemented for consecutive element wise jobs with different widths.");
      previous_width = width;
      i++;
    }
    if (width >= tensor_size_prod) {
      return false;
    }
    return true;
  }

  /**
   * @brief Constructs the transformed graph with split chains, concat, and reshape.
   *
   * Creates a new graph where the original chain is replicated into multiple
   * parallel chains based on hardware width constraints. Each parallel chain
   * processes a slice of the tensor data, maintaining the internal chain structure.
   *
   * The transformation process:
   * 1. Calculates split parameters (n_splits, base_split_len, final_split_len)
   * 2. Modifies original chain vertices to process first slice
   * 3. Clones entire chain (n_splits - 1) times for remaining slices
   * 4. Maintains internal chain edges in each cloned instance
   * 5. Adds concat operation to combine outputs from all chains
   * 6. Adds reshape operation to restore original tensor shape
   * 7. Updates isomorphism to map original vertices to all clones
   *
   * @param input_graph The matched chain subgraph.
   * @param isomorphism The chain isomorphism (modified to include clones).
   * @return Transformed graph with parallel chains, concat, and reshape.
   *
   * @note This function probably needs an aten::split function being added before each
   * split job. If someone uses this, add that.
   */
  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType ret_graph = input_graph;
    auto first_job = std::dynamic_pointer_cast<Job>(ret_graph[0]);
    int width = static_cast<int>(first_job->width());
    TensorSize sym_tensor_size = first_job->tensorSizes(0);
    std::vector<int> tensor_size;
    for (const SymDim& d : sym_tensor_size)
      tensor_size.push_back(d.concreteInt());
    int tensor_size_prod = 1;
    for (auto dim_size : tensor_size) {
      tensor_size_prod = tensor_size_prod * static_cast<int>(dim_size);
    }

    auto n_splits = (int)ceil((double)(tensor_size_prod) / (double)width);           // Number of jobs required
    auto base_split_len = (int)ceil((double)(tensor_size_prod) / (double)n_splits);  // Divide size evenly among jobs
    int final_split_len = base_split_len;
    if (tensor_size_prod % base_split_len != 0)
      final_split_len = tensor_size_prod - (n_splits - 1) * base_split_len;  // Last job holds leftover size

    int offset = base_split_len;
    std::vector<unsigned long int> original_vertices;
    for (auto v : boost::make_iterator_range(boost::vertices(ret_graph))) {
      original_vertices.push_back(v);
    }
    std::vector<VertexDescriptor> vertices_to_concat;
    original_vertex_to_cloned_vertices_.clear();
    // Do not clone the original vertices - instead, modify their attributes so that external edges can be reconnected.
    for (auto v : original_vertices) {
      auto job = std::dynamic_pointer_cast<Job>(ret_graph[v]);
      job->tensorSizes({{offset}});
    }
    vertices_to_concat.push_back(original_vertices.back());
    int current_offset = offset;
    for (int i = 1; i < n_splits; ++i) {
      if (i < (n_splits - 1)) {
        offset = base_split_len;
      } else {
        offset = final_split_len;
      }
      // Clone and connect all original vertices.
      VertexDescriptor previous_vertex;
      int j = 0;
      for (auto v : original_vertices) {
        auto k = std::dynamic_pointer_cast<VirtualNode>(ret_graph[v]);
        auto job = std::dynamic_pointer_cast<Job>(k->clone());
        job->tensorSizes({{offset}});
        VertexDescriptor current_vertex = boost::add_vertex(job, ret_graph);
        original_vertex_to_cloned_vertices_[v].push_back(current_vertex);
        if (j > 0) {
          auto [edge, edge_exists] = boost::edge(original_vertices.at(j - 1), original_vertices.at(j), ret_graph);
          if (!edge_exists)
            throw errors::Runtime("Why doesn't edge exist?");
          std::string tag = std::static_pointer_cast<Dependency>(ret_graph[edge])->argumentTag();
          boost::add_edge(previous_vertex, current_vertex, std::make_shared<Dependency>(-1, tag), ret_graph);
        }
        previous_vertex = current_vertex;
        j++;
      }
      vertices_to_concat.push_back(previous_vertex);
      current_offset += offset;
    }
    auto concat_layer = std::make_shared<VirtualNode>(
        -1, "aten::cat", "none", arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", true, py::int_(0)}}}),
        tensor_size_init({{tensor_size_prod}}));
    VertexDescriptor concat_vertex = boost::add_vertex(concat_layer, ret_graph);
    auto reshape_layer = std::make_shared<VirtualNode>(
        -1, "aten::reshape", "none",
        arg_init_list({{"self", {"Tensor", false, py::none()}}, {"shape", {"List[int]", true, py::cast(tensor_size)}}}),
        std::vector<std::vector<SymDim>>{sym_tensor_size});
    VertexDescriptor reshape_vertex = boost::add_vertex(reshape_layer, ret_graph);
    int idx = 0;
    for (auto vertex_to_concat : vertices_to_concat) {
      boost::add_edge(vertex_to_concat, concat_vertex, std::make_shared<Dependency>(-1, std::format("tensors[{}]", idx)), ret_graph);
      idx++;
    }
    boost::add_edge(concat_vertex, reshape_vertex, std::make_shared<Dependency>(-1, "self"), ret_graph);
    // Update the isomorphism to match each old node to all of the cloned new nodes
    auto old_iso = isomorphism;
    isomorphism.clear();
    // Iterate over the list of cloned vertices
    for (const auto& [ig_v, cloned_vs] : original_vertex_to_cloned_vertices_) {
      // match the original vertex with the uncloned vertex (this was originally the isomorphism)
      isomorphism[ig_v] = old_iso[ig_v];
      for (VertexDescriptor cloned_v : cloned_vs) {
        // Add each of the cloned vertices to the isomorphism, also matched to the original vertex
        isomorphism[cloned_v] = old_iso[ig_v];
      }
    }
    return ret_graph;
  }

  /**
   * @brief Provides edge reconstruction logic for connecting split chains.
   *
   * This function handles the complex task of reconnecting external edges after
   * chain splitting. It must:
   * 1. Broadcast incoming edges to all parallel chain instances
   * 2. Deduplicate outgoing edges and connect them to the reshape node
   *
   * The broadcasting is necessary because each parallel chain needs access to
   * the same input data (or appropriate slices). The deduplication is needed
   * because the external_outgoing_edges list contains one entry per cloned
   * vertex, but we only want one edge to each unique target.
   *
   * @return Lambda function that performs edge reconstruction. The returned lambda accepts:
   *         - external_incoming_edges: Edges from outside the chain to chain heads
   *         - external_outgoing_edges: Edges from chain tails to outside vertices
   *         - (unused): Vector of root vertices (not used in this implementation)
   *         - leaves: Vector containing the reshape vertex (leaves[0])
   *         - graph: The graph being modified
   *
   * @note The lambda captures `*this` by value to access original_vertex_to_cloned_vertices_.
   * @note Uses broadcast_to_vertices() from common/broadcast_concat.h to handle
   *       input broadcasting with necessary split operations.
   * @note Outgoing edges are deduplicated using std::set before reconnection.
   */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [*this](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
                   const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>&,
                   const std::vector<VertexDescriptor>& leaves, BaseLayerJobGraphType& graph) {
      std::map<VertexDescriptor, std::vector<VertexDescriptor>>
          broadcasting_vertices;                                               // List new vertices to be connected to existing src nodes
      std::map<VertexDescriptor, std::vector<std::string>> broadcasting_tags;  // List of edge tags corresponding to the above vertices
      for (auto& [src, old_trg, new_trg, i_edge_properties] : external_incoming_edges) {  // Iterate over all incoming edges
        std::string tag = std::static_pointer_cast<Dependency>(i_edge_properties)->argumentTag();
        broadcasting_vertices[src].push_back(new_trg);  // Push back each new target from this src
        broadcasting_tags[src].push_back(tag);
      }
      for (const auto& [src, new_trgs] : broadcasting_vertices) {  // For each src and its list of new targets
        broadcast_to_vertices(src, new_trgs, broadcasting_tags[src],
                              graph);  // Broadcast the src to the targets, inserting necessary splits
      }
      // Reconnect unique external outgoing edges from the last original vertex to aten::reshape.
      // The list of edges will contain an entry for each of the cloned nodes: capture only unique targets
      std::set<std::pair<VertexDescriptor, EdgeType>> unique_trgs;
      std::ranges::transform(external_outgoing_edges, std::inserter(unique_trgs, unique_trgs.begin()),
                             [](auto e) { return std::make_pair(e.src_trg, e.edge_properties); });
      for (const auto& [trg, edge_properties] : unique_trgs) {
        // Connect target to aten::reshape node at leaf 0
        boost::add_edge(leaves[0], trg, edge_properties, graph);
      }
    };
  }
};

namespace split_element_wise_job_chains_register {
/**
 * @brief Factory function to create a SplitElementWiseJobChainsIsomorphism instance.
 *
 * Creates the pattern graph (two connected vertices representing an edge) and
 * instantiates the isomorphism with the specified job mappings. The pattern
 * graph is used to match edge-connected job pairs in the target graph.
 *
 * @param job_mappings List of job mapping names to match for chain formation
 *                     (e.g., ["alu_add", "alu_mul"]).
 * @return Shared pointer to the configured isomorphism instance.
 *
 * @par Example
 * @code
 * auto iso = split_element_wise_job_chains_isomorphism({"alu_add", "alu_mul"});
 * apply_isomorphism(graph, iso);
 * @endcode
 */
std::shared_ptr<SplitElementWiseJobChainsIsomorphism> split_element_wise_job_chains_isomorphism(std::vector<std::string> job_mappings) {
  BaseLayerJobGraphType input_graph;
  auto job0 = std::make_shared<ghl::BaseNode>(0);
  auto job1 = std::make_shared<ghl::BaseNode>(1);
  boost::add_vertex(job0, input_graph);
  boost::add_vertex(job1, input_graph);
  boost::add_edge(0, 1, input_graph);
  return std::make_shared<SplitElementWiseJobChainsIsomorphism>(input_graph, job_mappings);
}

/**
 * @brief Isomorphism factory function for Python binding registration.
 *
 * This lambda extracts the "job_mappings" parameter from Python kwargs and
 * creates a SplitElementWiseJobChainsIsomorphism instance. Used by the
 * REGISTER_ISOMORPHISM macro to enable dynamic lookup by name.
 *
 * @par Python Usage
 * @code{.py}
 * apply_isomorphism(
 *     layer_job_graph,
 *     "split_element_wise_job_chains",
 *     job_mappings=["alu_add", "alu_mul"]
 * )
 * @endcode
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return split_element_wise_job_chains_isomorphism(kwargs["job_mappings"].cast<std::vector<std::string>>());
};

/**
 * @brief Registers the split_element_wise_job_chains isomorphism in the global registry.
 *
 * This macro invocation registers the isomorphism under the name
 * "split_element_wise_job_chains", making it available for dynamic lookup via
 * get_isomorphism() and apply_isomorphism().
 *
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */
REGISTER_ISOMORPHISM("split_element_wise_job_chains")
}  // namespace split_element_wise_job_chains_register