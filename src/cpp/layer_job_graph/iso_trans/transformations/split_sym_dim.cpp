/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_sym_dim.cpp
 * @brief Symbolic dimension splitting transformation for batch processing.
 *
 * This file implements the split_sym_dim transformation, which resolves symbolic
 * dimensions (e.g., batch size) by replicating portions of the job graph. This
 * enables e.g. converting MMs to MVMs for AIMC computation.
 *
 * The transformation identifies a tagged symbolic dimension, filters the graph to
 * find splittable nodes, replicates those nodes for each batch element, and inserts
 * slice/concatenation operations at the boundaries.
 *
 * @see register_transformation.h
 * @see REGISTER_TRANSFORMATION
 */

#include <boost/range/adaptor/transformed.hpp>
#include "../../../layers/layer.h"
#include "../../../utils/errors.h"
#include "../../../utils/iterators.h"
#include "../../../utils/regex.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

using Vertex = LayerJobGraphType::VertexDescriptor;
using Edge = LayerJobGraphType::EdgeDescriptor;

/**
 * @struct SymIdx
 * @brief Index pair for locating a symbolic dimension within a node's tensors.
 *
 * This helper structure stores the location of a symbolic dimension by identifying
 * both the tensor index and the dimension index within that tensor. Used by the
 * split_sym_dim transformation to locate and manipulate specific symbolic dimensions.
 *
 * @see contains_target_sym_dim()
 */
struct SymIdx {
  int tensor_idx = -1;  ///< Index of the tensor containing the symbolic dimension
  int dim_idx = -1;     ///< Index of the dimension within the tensor
};

/**
 * @brief Checks if a node contains a target symbolic dimension.
 *
 * Searches through all tensor sizes in the node to find a dimension matching
 * the target symbolic dimension name. Supports both exact and fuzzy matching.
 *
 * @param node The virtual node to search.
 * @param trg_dim The target symbolic dimension name to find.
 * @param fuzzy If true, matches dimensions containing trg_dim as a substring.
 *              If false, requires exact match.
 * @return Optional SymIdx containing the location if found, std::nullopt otherwise.
 *
 * @par Example
 * @code
 * auto node = std::make_shared<VirtualNode>(...);
 * if (auto idx = contains_target_sym_dim(node, "s0")) {
 *     // Found at tensor idx->tensor_idx, dimension idx->dim_idx
 * }
 * @endcode
 */
std::optional<SymIdx> contains_target_sym_dim(VNodePtr node, const std::string& trg_dim, bool fuzzy = true) {
  int tensor_idx = 0;
  for (TensorSize& tensor_size : node->tensorSizes()) {
    int dim_idx = 0;
    for (SymDim& dim : tensor_size) {
      if (dim.symInt() == trg_dim)
        return SymIdx(tensor_idx, dim_idx);
      if (fuzzy && dim.symInt().find(trg_dim) != std::string::npos)
        return SymIdx(tensor_idx, dim_idx);
      dim_idx++;
    }
    tensor_idx++;
  }
  return std::nullopt;
}

/**
 * @brief Reduces a symbolic dimension in a tensor size by dividing by a concrete value.
 *
 * Finds all dimensions in the tensor size that match the target symbolic dimension
 * and divides them by the concrete integer value. Marks the dimensions as resolved.
 *
 * @param tensor_size The tensor size to modify (modified in-place).
 * @param trg_dim The target symbolic dimension name to reduce.
 * @param concrete_sym_int The concrete value to divide the dimension by.
 *
 * @par Example
 * If a tensor has shape [s0, 128] and s0=4, calling this with concrete_sym_int=4
 * will change the shape to [1, 128].
 */
void reduce_tensor_size_sym_dim(TensorSize& tensor_size, const std::string& trg_dim, int concrete_sym_int) {
  for (SymDim& dim : tensor_size)
    // if (dim.symInt() == trg_dim)
    if (dim.symInt().find(trg_dim) != std::string::npos) {
      dim.resolve(true);
      dim /= concrete_sym_int;
    }
}

/**
 * @brief Reduces symbolic dimensions in all tensor sizes and arguments of a node.
 *
 * Applies reduce_tensor_size_sym_dim to all tensor sizes in the node, and also
 * processes input arguments that contain symbolic dimensions (SymDim or List[SymDim]).
 *
 * @param node The virtual node to modify (modified in-place).
 * @param trg_dim The target symbolic dimension name to reduce.
 * @param concrete_sym_int The concrete value to divide the dimension by.
 *
 * @par Example
 * @code
 * auto node = std::make_shared<VirtualNode>(...);
 * reduce_sym_dim(node, "s0", 4);  // Divides all s0 dimensions by 4
 * @endcode
 */
void reduce_sym_dim(VNodePtr node, const std::string& trg_dim, int concrete_sym_int) {
  for (TensorSize& tensor_size : node->tensorSizes())
    reduce_tensor_size_sym_dim(tensor_size, trg_dim, concrete_sym_int);

  for (const auto& [name, const_arg] : node->inputArguments()) {
    argument& arg = node->inputArgument(name);  // Get non-const argument
    reduce_tensor_size_sym_dim(arg.shape(), trg_dim, concrete_sym_int);

    if (arg.type() == "SymDim") {
      auto constant_value = py::cast<SymDim>(arg.constantValue());
      if (constant_value.symInt() == trg_dim) {
        constant_value.resolve(true);
        constant_value /= concrete_sym_int;
        arg.constantValue(py::cast(constant_value));
      }
    } else if (arg.type() == "List[SymDim]") {
      auto constant_value = py::cast<std::vector<SymDim>>(arg.constantValue());
      reduce_tensor_size_sym_dim(constant_value, trg_dim, concrete_sym_int);

      arg.constantValue(py::cast(constant_value));
    }
  }
}

/**
 * @brief Checks if a node is marked to not be split.
 *
 * Nodes can be explicitly marked with a "batching" argument of type "dont_split"
 * to prevent them from being replicated during symbolic dimension splitting.
 *
 * @param node The virtual node to check.
 * @return true if the node should not be split, false otherwise.
 */
bool dont_split(VNodePtr node) {
  if (auto arguments = node->inputArguments(); arguments.contains("batching") && arguments["batching"].type() == "dont_split")
    return true;
  return false;
}

/**
 * @brief Checks if a node is explicitly marked to be split.
 *
 * Nodes can be explicitly marked with a "batching" argument of type "do_split"
 * to force them to be replicated during symbolic dimension splitting. This is
 * needed for nodes that don't contain the SymDim, but should be split anyways,
 * e.g. an accumulation along the symbolic node.
 *
 * @param node The virtual node to check.
 * @return true if the node should be split, false otherwise.
 */
bool do_split(VNodePtr node) {
  if (auto arguments = node->inputArguments(); arguments.contains("batching") && arguments["batching"].type() == "do_split")
    return true;
  return false;
}

/**
 * @brief Determines if a vertex is eligible for splitting.
 *
 * A vertex is splittable if:
 * - It is explicitly marked with do_split(), OR
 * - It is not marked with dont_split() AND
 * - It has both incoming and outgoing edges AND
 * - It contains the target symbolic dimension
 *
 * @param v The vertex descriptor to check.
 * @param g The job graph containing the vertex.
 * @param trg_dim The target symbolic dimension name.
 * @return true if the vertex should be split, false otherwise.
 */
bool is_splittable(Vertex v, const BaseLayerJobGraphType& g, const std::string& trg_dim) {
  auto node = std::dynamic_pointer_cast<VirtualNode>((g)[v]);
  if (do_split(node))
    return true;
  if (dont_split(node) || (b::in_degree(v, g) == 0 || b::out_degree(v, g) == 0) || contains_target_sym_dim(node, trg_dim) == std::nullopt)
    return false;
  return true;
}
/**
 * @brief Filter predicate for selecting vertices to split in symbolic dimension transformation.
 *
 * SplitVertexFilter is used with boost::filtered_graph to identify which vertices
 * in the job graph should be split when resolving symbolic dimensions. A vertex is
 * considered splittable if it contains the target symbolic dimension and meets
 * certain criteria (not marked as dont_split, has both incoming and outgoing edges).
 *
 * @see split_sym_dim
 * @see is_splittable()
 */
struct SplitVertexFilter {
  const BaseLayerJobGraphType* g_{};  ///< Pointer to the job graph being filtered
  std::string trg_dim_{};             ///< Target symbolic dimension to split

  /**
   * @brief Default constructor for uninitialized filter.
   */
  explicit SplitVertexFilter() = default;

  /**
   * @brief Constructs a vertex filter for the given graph and target dimension.
   *
   * @param g The job graph to filter.
   * @param trg_dim The symbolic dimension name to target for splitting.
   */
  explicit SplitVertexFilter(const BaseLayerJobGraphType& g, std::string trg_dim) : g_(&g), trg_dim_(std::move(trg_dim)) {}

  /**
   * @brief Filter predicate determining if a vertex should be included.
   *
   * @param v Vertex descriptor to test.
   * @return true if the vertex is splittable, false otherwise.
   */
  bool operator()(const BaseLayerJobGraphType::vertex_descriptor& v) const { return is_splittable(v, *g_, trg_dim_); }
};

/**
 * @brief Filter predicate for selecting edges to split in symbolic dimension transformation.
 *
 * SplitEdgeFilter is used with boost::filtered_graph to identify which edges
 * in the job graph should be included when splitting symbolic dimensions. An edge
 * is included only if both its source and target vertices are splittable.
 *
 * This ensures that the filtered subgraph contains only edges connecting nodes
 * that will be replicated during the split operation, maintaining graph connectivity
 * within the split region.
 *
 * @see split_sym_dim
 * @see SplitVertexFilter
 * @see is_splittable()
 */
struct SplitEdgeFilter {
  const BaseLayerJobGraphType* g_{};  ///< Pointer to the job graph being filtered
  std::string trg_dim_{};             ///< Target symbolic dimension to split

  /**
   * @brief Default constructor for uninitialized filter.
   */
  explicit SplitEdgeFilter() = default;

  /**
   * @brief Constructs an edge filter for the given graph and target dimension.
   *
   * @param g The job graph to filter.
   * @param trg_dim The symbolic dimension name to target for splitting.
   */
  explicit SplitEdgeFilter(const BaseLayerJobGraphType& g, std::string trg_dim) : g_(&g), trg_dim_(std::move(trg_dim)) {}

  /**
   * @brief Filter predicate determining if an edge should be included.
   *
   * An edge is included if both its source and target vertices are splittable,
   * ensuring the filtered graph maintains proper connectivity.
   *
   * @param e Edge descriptor to test.
   * @return true if both endpoints are splittable, false otherwise.
   */
  bool operator()(const BaseLayerJobGraphType::edge_descriptor& e) const {
    return is_splittable(b::source(e, *g_), *g_, trg_dim_) && is_splittable(b::target(e, *g_), *g_, trg_dim_);
  }
};

/**
 * @brief Transformation that resolves symbolic dimensions by replicating graph nodes.
 *
 * This transformation implements batch processing by splitting the job graph along
 * a symbolic dimension (typically batch size). It identifies nodes containing the
 * target dimension, replicates them for each batch element, and inserts slice and
 * concatenation operations at the boundaries.
 *
 * The transformation operates in several phases:
 * 1. Find the tagged symbolic dimension (from trace_ops::tag_input nodes)
 * 2. Filter the graph to identify splittable vertices and edges
 * 3. Replicate filtered nodes for each batch element
 * 4. Insert slice operations at inputs to extract per-batch data
 * 5. Insert concatenation operations at outputs to merge results
 *
 * @param kwargs Python keyword arguments containing:
 *               - `layer_job_graph`: The LayerJobGraph to transform (required)
 *
 * @par Example Usage (from Python)
 * @code{.py}
 * traceb.apply_transformation(
 *     graph,
 *     "split_sym_dim"
 * )
 * @endcode
 *
 * @par Graph Transformation
 * Before:
 * @code
 * Input[s0, 128] -> Op[s0, 128] -> Output[s0, 128]
 * @endcode
 *
 * After (with s0=4):
 * @verbatim
 * Input[4, 128] -> Slice[0:1] -> Op[1, 128] --+
 *               -> Slice[1:2] -> Op[1, 128] --+--> Concat -> Output[4, 128]
 *               -> Slice[2:3] -> Op[1, 128] --+
 *               -> Slice[3:4] -> Op[1, 128] --+
 * @endverbatim
 *
 * @note If no tagged symbolic dimension is found or if the concrete value is 1,
 *       the transformation returns without modifying the graph.
 *
 * @see SplitVertexFilter
 * @see SplitEdgeFilter
 * @see is_splittable()
 */
transformationFunctionSignature split_sym_dim = [](const py::kwargs& kwargs) {
  using FilteredGraphType = b::filtered_graph<BaseLayerJobGraphType, SplitEdgeFilter, SplitVertexFilter>;
  LayerJobGraph& graph = kwargs["layer_job_graph"].cast<LayerJobGraph&>();
  BaseLayerJobGraphType base = graph.graph();
  auto find_trg_dim = [base]() {
    for (auto [v, node] : vertices_as_shared_ptr<VirtualNode>(base))
      if (auto arguments = node->inputArguments(); node->opName() == "aten::alias" && arguments.contains("tagged_input"))
        for (TensorSize& tensor_size : node->tensorSizes())
          for (SymDim& dim : tensor_size)
            if (dim.isConcrete() == false)
              return std::make_pair(dim.symInt(), dim.resolve(true));
    return std::make_pair(std::string(), -1);
  };
  auto [trg_dim, concrete_sym_int] = find_trg_dim();
  if (trg_dim.empty()) {
    spdlog::debug("No tagged symbolic dimension found. Returning");
    return;
  } else if (concrete_sym_int == 1)
    return;
  FilteredGraphType nodes_to_split(base, SplitEdgeFilter{base, trg_dim}, SplitVertexFilter{base, trg_dim});

  std::vector<BaseLayerJobGraphType::vertex_descriptor> filtered_vertices;
  for (auto v : b::make_iterator_range(b::vertices(nodes_to_split))) {
    filtered_vertices.push_back(v);
  }

  struct EdgeInfo {
    Vertex u;
    Vertex v;
    DependencyEdgePtr edge;
  };
  std::vector<EdgeInfo> filtered_edges;
  for (auto [e, edge] : edges_as_shared_ptr<Dependency>(nodes_to_split)) {
    Vertex u = b::source(e, nodes_to_split);
    Vertex v = b::target(e, nodes_to_split);
    filtered_edges.push_back({u, v, edge});
  }

  std::map<Vertex, std::vector<Vertex>> root_inputs;
  std::map<Vertex, std::vector<Vertex>> leaf_outputs;
  for (auto [v, node] : vertices_as_shared_ptr<VirtualNode>(nodes_to_split)) {
    reduce_sym_dim(node, trg_dim, concrete_sym_int);
    for (auto e : b::make_iterator_range(b::in_edges(v, base))) {
      Vertex src = b::source(e, base);
      if (std::find(filtered_vertices.begin(), filtered_vertices.end(), src) == filtered_vertices.end()) {
        root_inputs[v].push_back(src);
      }
    }
    for (auto e : b::make_iterator_range(b::out_edges(v, base))) {
      Vertex trg = b::target(e, base);
      if (std::find(filtered_vertices.begin(), filtered_vertices.end(), trg) == filtered_vertices.end()) {
        leaf_outputs[v].push_back(trg);
      }
    }
  }

  BaseLayerJobGraphType expanded = base;
  std::map<Vertex, std::vector<Vertex>> vertex_copies;
  for (auto [v, node] : vertices_as_shared_ptr<VirtualNode>(nodes_to_split)) {
    node->inputArgument("original_id", false) = argument("info", true, py::cast(v));
    node->inputArgument("batch_index", false) = argument("info", true, py::cast(0));
    for (int batch_index = 1; batch_index < concrete_sym_int; ++batch_index) {
      auto cloned_node = node->clone();
      std::dynamic_pointer_cast<VirtualNode>(cloned_node)->inputArgument("batch_index", false) =
          argument("info", true, py::cast(batch_index));
      Vertex cv = b::add_vertex(cloned_node, expanded);
      vertex_copies[v].push_back(cv);
    }
  }

  for (const auto& info : filtered_edges) {
    auto it_u = vertex_copies.find(info.u);
    auto it_v = vertex_copies.find(info.v);
    if (it_u == vertex_copies.end() || it_v == vertex_copies.end())
      throw errors::Verify("Why would there be an edge whose corresponding vertices weren't copied?");
    std::size_t count = std::min(it_u->second.size(), it_v->second.size());
    for (std::size_t idx = 0; idx < count; ++idx) {
      b::add_edge(it_u->second[idx], it_v->second[idx], info.edge->clone(), expanded);
    }
  }

  for (const auto& kv : root_inputs) {
    Vertex orig = kv.first;
    auto orig_node = std::dynamic_pointer_cast<VirtualNode>(base[orig]);
    // store and remove original boundary edges
    std::vector<DependencyEdgePtr> orig_edges;
    for (const auto& incoming : kv.second) {
      auto [edge, edge_exists] = b::edge(incoming, orig, expanded);
      orig_edges.push_back(std::static_pointer_cast<Dependency>(expanded[edge]));
      b::remove_edge(incoming, orig, expanded);
    }

    std::vector<Vertex> versions;
    versions.push_back(orig);
    auto it = vertex_copies.find(orig);
    if (it != vertex_copies.end())
      versions.insert(versions.end(), it->second.begin(), it->second.end());
    int batch_idx = 0;
    for (auto target_v : versions) {
      int edge_idx = 0;
      for (const auto& src_v : kv.second) {
        Vertex vv = src_v;
        auto src_node = std::dynamic_pointer_cast<VirtualNode>(base[src_v]);
        if (auto sym_idx = contains_target_sym_dim(src_node, trg_dim)) {
          auto slice_node = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                          arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                         {"dim", {"int", false, py::int_(sym_idx->dim_idx)}},
                                                                         {"start", {"int", false, py::int_(batch_idx)}},
                                                                         {"end", {"int", false, py::int_(batch_idx + 1)}}}),
                                                          std::vector<TensorSize>({src_node->tensorSizes()[0]}));
          reduce_sym_dim(slice_node, trg_dim, concrete_sym_int);
          Vertex slice_v = b::add_vertex(slice_node, expanded);
          b::add_edge(src_v, slice_v, std::make_shared<Dependency>(-1, "self"), expanded);
          b::add_edge(slice_v, target_v, orig_edges[edge_idx]->clone(), expanded);
        } else if (src_node->dynamicDims().size() == 1 && src_node->dynamicDims()[0].symInt().find(trg_dim) != std::string::npos) {
          auto div_node = std::make_shared<VirtualNode>(
              -1, "trace_ops::floor_div", "none",
              arg_init_list({{"a", {"int", false, py::none()}}, {"b", {"int", false, py::int_(concrete_sym_int)}}}),
              std::vector<TensorSize>({1}));
          Vertex div_v = b::add_vertex(div_node, expanded);
          b::add_edge(src_v, div_v, std::make_shared<Dependency>(-1, "a"), expanded);
          b::add_edge(div_v, target_v, orig_edges[edge_idx]->clone(), expanded);
        } else {
          b::add_edge(src_v, target_v, orig_edges[edge_idx]->clone(), expanded);
        }
        edge_idx++;
      }
      batch_idx++;
    }
  }

  for (const auto& kv : leaf_outputs) {
    Vertex orig = kv.first;
    auto orig_node = std::dynamic_pointer_cast<VirtualNode>(expanded[orig]);
    auto sym_idx = contains_target_sym_dim(orig_node, trg_dim);
    if (!sym_idx)
      throw errors::Verify(std::format("Node {} ({}) is a leaf output of the split but does not carry the split symbol {}", orig,
                                       orig_node->opName(), trg_dim));
    // store and remove original boundary edges
    std::vector<DependencyEdgePtr> orig_edges;
    for (const auto& outgoing : kv.second) {
      auto [edge, edge_exists] = b::edge(orig, outgoing, expanded);
      orig_edges.push_back(std::static_pointer_cast<Dependency>(expanded[edge]));
      b::remove_edge(orig, outgoing, expanded);
    }

    std::vector<Vertex> versions;
    versions.push_back(orig);
    auto it = vertex_copies.find(orig);
    if (it != vertex_copies.end())
      versions.insert(versions.end(), it->second.begin(), it->second.end());
    TensorSizes cat_tensor_size = orig_node->tensorSizes();
    cat_tensor_size[sym_idx->tensor_idx][sym_idx->dim_idx] = concrete_sym_int;
    auto concat_layer = std::make_shared<VirtualNode>(
        -1, "aten::cat", "none",
        arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", true, py::int_(sym_idx->dim_idx)}}}),
        cat_tensor_size);

    Vertex concat_v = b::add_vertex(concat_layer, expanded);

    for (std::size_t idx = 0; idx < versions.size(); ++idx) {
      Vertex lv = versions[idx];
      auto new_edge = std::make_shared<Dependency>(-1, std::format("tensors[{}]", idx));
      b::add_edge(lv, concat_v, new_edge, expanded);
    }
    int edge_idx = 0;
    for (const auto& outgoing : kv.second) {
      b::add_edge(concat_v, outgoing, orig_edges[edge_idx]->clone(), expanded);
      edge_idx++;
    }
  }
  graph.graph() = expanded;
  graph.topological_sort_longest_path();
  return;
};

namespace {
REGISTER_TRANSFORMATION("split_sym_dim", split_sym_dim)
}  // namespace
