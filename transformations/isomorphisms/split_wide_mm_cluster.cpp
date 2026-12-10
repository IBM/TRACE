/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file split_wide_mm_cluster.cpp
 * @brief Isomorphism that splits a wide `cluster_vmm` job over several
 * cluster-sized slices using the cluster tiling algorithm.
 *
 * A `trace_ops::dense_layer` job mapped to `cluster_vmm` is split across slices
 * determined by the cluster tiling algorithm for leaf configuration L (with
 * leaf output width / tile size fixed to 512). The number of slices is
 * `ceil(cluster_n * L / 4)`, where `cluster_n = ceil(rows / 512)`, `cluster_m =
 * ceil(columns / 512)`, and L in {1, 2, 4} is selected based on `num_clusters`
 * and matrix dimensions. The weights are cut with `aten::slice.Tensor` and the
 * slice outputs are joined by one `aten::cat` job along the last dimension,
 * mapped to the system op of type `cat`. With `split_bias_act` the
 * `cluster_silu` and `cluster_mul` jobs that follow the matrix multiplication
 * (and the virtual `aten::split`/`getitem` nodes between them) are duplicated
 * per slice and split together with it. If the bound nodes contain an
 * `aten::split` (gate and up projections that are fused into one weight), the
 * weight rows are first interleaved so that every slice holds the same share of
 * both halves. Edges between the nodes of one slice are ATOMIC, and the
 * `cluster_vmm` jobs of consecutive slices are connected by SYNCHRONOUS edges.
 *
 * @par Arguments (from the pipeline step)
 * - `system` (System, required): Hardware system definition used to derive
 * `num_clusters` and the op of type `cat` (the single op of that type in the
 * system) that executes the joining `aten::cat`.
 * - `num_clusters` (int, optional): Number of cluster_vmm resources, overrides
 * the count derived from `system`.
 * - `split_bias_act` (bool, required): split the bound
 * `cluster_silu`/`cluster_mul` jobs with the matrix multiplication.
 *
 * @par Design
 * - Slice count: the cluster tiling algorithm (see common/cluster_split_l.h)
 * selects L from the weight shape and the number of `cluster_vmm` resources,
 * using a fixed leaf output width (tile size) of 512. The slice count follows
 *   from L as described above. There is no per-step width limit.
 * - Row distribution: if `rows` is not divisible by the slice count, the first
 * `rows % n_splits` slices get one extra row.
 * - Bound jobs: the jobs that are split together with the matrix multiplication
 * are recognised by their mapping
 *   (`cluster_silu`, `cluster_mul`). The last dimension of every tensor of a
 * bound node (and the `split_size` of an `aten::split`) must be divisible by
 * the slice count, otherwise the transformation throws.
 * - Attributes: every slice job (`cluster_vmm`, `cluster_silu`, `cluster_mul`)
 * carries the constant argument `L` (int, the selected leaf configuration),
 * readable in latency lambdas as `job.inputArguments()["L"].constantValue()`.
 *   If the matrix multiplication has a `batch_index` argument, it is copied to
 * the weight slices, the interleaving nodes and the joining `aten::cat`.
 * - Joining cat: the `aten::cat` that joins the slice outputs is a `Job` mapped
 * to the op of type `cat` found in the system (not a fixed name), and its width
 * is the width of that op. The mapping is set here because `map_jobs` and
 *   `lower_layers_to_jobs` run before this split. The weight-interleaving
 * `aten::cat` (dim 0) and the weight slices are virtual nodes and are not
 * mapped to a resource.
 *
 * @par Limitations
 * - Slices are not bound to specific clusters: no cluster id or cluster mapping
 * attribute is set on the slice jobs. The resource each slice runs on is chosen
 * later by job placement (the `place_jobs` pipeline step).
 *
 * @see common/cluster_split.h
 * @see common/cluster_split_l.h
 * @see common/cluster_split_cat.h
 * @see split_wide_mm.cpp
 */

#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../system/system.h"
#include "../../../utils/errors.h"
#include "../../edge.h"
#include "common/cluster_split.h"
#include "common/cluster_split_cat.h"
#include "common/cluster_split_l.h"
#include "common/mm.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"
#include <algorithm>
#include <format>
#include <map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace {

struct EdgeCopy {
  Vertex source;
  Vertex target;
  std::string tag;
  bool data_dependency;
};

std::vector<EdgeCopy> take_edges_inside(BaseLayerJobGraphType &graph,
                                        const std::vector<Vertex> &vertices) {
  std::vector<EdgeCopy> edges;
  for (Vertex v : vertices)
    for (auto e : b::make_iterator_range(b::out_edges(v, graph)))
      if (std::ranges::find(vertices, b::target(e, graph)) != vertices.end()) {
        auto dependency = std::static_pointer_cast<Dependency>(graph[e]);
        edges.push_back({v, b::target(e, graph), dependency->argumentTag(),
                         dependency->hasDataDependency()});
      }
  return edges;
}

} // namespace

/** @brief Isomorphism that splits wide `cluster_vmm` dense layers; see the file
 * documentation. */
class SplitWideMMClusterIsomorphism : public IsomorphismType {
  int num_clusters_;
  bool split_bias_act_;
  ClusterCatOp cat_op_;

  VertexType weight_node(const BaseLayerJobGraphType &graph,
                         Vertex mm_vertex) const {
    for (auto e : b::make_iterator_range(b::in_edges(mm_vertex, graph)))
      if (std::static_pointer_cast<Dependency>(graph[e])->argumentTag() ==
          "mat2")
        return graph[b::source(e, graph)];
    throw errors::Runtime(
        "split_wide_mm_cluster: the cluster_vmm job has no 'mat2' input");
  }

  /**
   * @brief Builds all slices and returns the vertices of the slice results in
   * slice order.
   *
   * Every slice job (`cluster_vmm`, `cluster_silu`, `cluster_mul`) gets the
   * constant argument `L` = `leaf_config`.
   */
  std::vector<Vertex> add_slices(BaseLayerJobGraphType &graph,
                                 const ClusterSplitRoles &roles, int n_splits,
                                 int rows, int columns, int leaf_config,
                                 std::optional<int> batch_index,
                                 Vertex slice_source) {
    const std::vector<EdgeCopy> internal_edges =
        take_edges_inside(graph, roles.bound);
    for (Vertex v : roles.bound)
      b::clear_vertex(v, graph);
    std::map<Vertex, std::shared_ptr<VirtualNode>> templates;
    for (Vertex v : roles.bound) {
      auto node = std::dynamic_pointer_cast<VirtualNode>(graph[v]);
      scale_cluster_node(*node, n_splits);
      if (std::dynamic_pointer_cast<Job>(node))
        node->inputArgument("L", false) =
            argument("info", true, py::int_(leaf_config));
      templates[v] = node;
    }

    const std::vector<int> slice_rows = compute_split_sizes(rows, n_splits);
    std::vector<Vertex> tails;
    Vertex previous_mm = ULONG_MAX;
    int current_offset = 0;
    for (int i = 0; i < n_splits; i++) {
      std::map<Vertex, Vertex>
          vertex_of; // bound vertex -> vertex of this slice; the first slice
                     // reuses the originals
      for (Vertex v : roles.bound)
        vertex_of[v] =
            (i == 0) ? v
                     : b::add_vertex(std::dynamic_pointer_cast<VirtualNode>(
                                         templates[v]->clone()),
                                     graph);
      for (const EdgeCopy &edge : internal_edges)
        b::add_edge(
            vertex_of[edge.source], vertex_of[edge.target],
            std::make_shared<Dependency>(-1, edge.tag, edge.data_dependency,
                                         SchedulingDependencyType::ATOMIC),
            graph);

      const Vertex mm = vertex_of[roles.mm];
      Vertex weight_slice =
          b::add_vertex(make_weight_slice(current_offset, slice_rows[i],
                                          columns, batch_index),
                        graph);
      current_offset += slice_rows[i];
      b::add_edge(slice_source, weight_slice,
                  std::make_shared<Dependency>(-1, "self"), graph);
      b::add_edge(weight_slice, mm, std::make_shared<Dependency>(-1, "mat2"),
                  graph);
      b::add_edge(roles.input, mm, std::make_shared<Dependency>(-1, "self"),
                  graph);
      if (previous_mm != ULONG_MAX)
        b::add_edge(
            previous_mm, mm,
            std::make_shared<Dependency>(-1, "synchronous", false,
                                         SchedulingDependencyType::SYNCHRONOUS),
            graph);
      previous_mm = mm;
      tails.push_back(vertex_of[roles.tail]);
    }
    return tails;
  }

public:
  SplitWideMMClusterIsomorphism(const BaseLayerJobGraphType &input_graph,
                                int num_clusters, bool split_bias_act,
                                ClusterCatOp cat_op)
      : IsomorphismType(input_graph), num_clusters_(num_clusters),
        split_bias_act_(split_bias_act), cat_op_(std::move(cat_op)) {}

  VertexCompFunction vertex_comp_function() { return matched_op_name(); }

  /** @brief Valid for `cluster_vmm` dense layers that require more than one
   * slice under the cluster tiling algorithm. */
  bool is_isomorphism_valid(const BaseLayerJobGraphType &graph,
                            const IsoMap &isomorphism) {
    const Vertex mm_vertex = isomorphism.at(kMmPatternVertex).at(0);
    auto mm = std::dynamic_pointer_cast<Job>(graph[mm_vertex]);
    if (mm == nullptr || mm->mapping() != "cluster_vmm")
      return false;
    auto weight =
        std::dynamic_pointer_cast<VirtualNode>(weight_node(graph, mm_vertex));
    if (weight == nullptr)
      return false;
    const int rows = static_cast<int>(weight->tensorSizes(0)[0]);
    const int columns = static_cast<int>(weight->tensorSizes(0)[1]);
    const int n_splits = compute_tiling_slices(rows, columns, num_clusters_);
    return n_splits > 1;
  }

  /** @brief Adds the bound nodes and the consumers of the last bound node to
   * the isomorphism. */
  IsoMap specialize_isomorphism(const BaseLayerJobGraphType &graph,
                                const IsoMap &isomorphism) {
    if (!is_isomorphism_valid(graph, isomorphism))
      return isomorphism;
    const Vertex mm_vertex = isomorphism.at(kMmPatternVertex).at(0);
    const std::vector<Vertex> bound =
        split_bias_act_ ? collect_bound_vertices(graph, mm_vertex)
                        : std::vector<Vertex>{mm_vertex};
    std::vector<Vertex> leaves;
    find_bound_tail(graph, bound, leaves);
    IsoMap specialized = isomorphism;
    int key = static_cast<int>(specialized.size());
    for (Vertex v : bound)
      if (v != mm_vertex)
        specialized[key++] = {v};
    for (Vertex v : leaves)
      specialized[key++] = {v};
    return specialized;
  }

  BaseLayerJobGraphType
  construct_desired_graph(const BaseLayerJobGraphType &input_graph, IsoMap &) {
    BaseLayerJobGraphType ret_graph = input_graph;
    const ClusterSplitRoles roles = identify_cluster_split_roles(ret_graph);
    auto mm_node = std::dynamic_pointer_cast<Job>(ret_graph[roles.mm]);
    auto weight =
        std::dynamic_pointer_cast<VirtualNode>(ret_graph[roles.weight]);
    auto tail_node =
        std::dynamic_pointer_cast<VirtualNode>(ret_graph[roles.tail]);
    const int rows = static_cast<int>(weight->tensorSizes(0)[0]);
    const int columns = static_cast<int>(weight->tensorSizes(0)[1]);
    const int n_splits = compute_tiling_slices(rows, columns, num_clusters_);
    const int leaf_config =
        compute_tiling_leaf_config(rows, columns, num_clusters_);
    std::optional<int> batch_index;
    if (mm_node->containsInputArgument("batch_index"))
      batch_index = py::cast<int>(
          mm_node->inputArgument("batch_index", true).constantValue());

    const bool interleave = std::ranges::any_of(roles.bound, [&](Vertex v) {
      return std::dynamic_pointer_cast<VirtualNode>(ret_graph[v])->opName() ==
             "aten::split";
    });
    const Vertex slice_source =
        interleave ? add_interleaved_weights(ret_graph, roles.weight, n_splits,
                                             rows, columns, batch_index)
                   : roles.weight;

    const TensorSizes joined_sizes = tail_node->tensorSizes();
    std::vector<std::pair<Vertex, EdgeType>> leaf_edges;
    for (Vertex leaf : roles.leaves)
      for (auto e : b::make_iterator_range(b::in_edges(leaf, ret_graph)))
        if (b::source(e, ret_graph) == roles.tail)
          leaf_edges.emplace_back(leaf, ret_graph[e]);

    const std::vector<Vertex> tails =
        add_slices(ret_graph, roles, n_splits, rows, columns, leaf_config,
                   batch_index, slice_source);
    auto concat = std::make_shared<Job>(
        -1, "aten::cat", cat_op_.mapping, cat_op_.width,
        arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}},
                       {"dim", {"int", false, py::int_(-1)}}}),
        joined_sizes);
    if (batch_index)
      concat->inputArgument("batch_index", false) =
          argument("info", true, py::int_(*batch_index));
    const Vertex concat_vertex = b::add_vertex(concat, ret_graph);
    for (size_t i = 0; i < tails.size(); i++)
      b::add_edge(
          tails[i], concat_vertex,
          std::make_shared<Dependency>(-1, std::format("tensors[{}]", i)),
          ret_graph);
    for (auto &[leaf, edge] : leaf_edges)
      b::add_edge(concat_vertex, leaf, edge, ret_graph);
    return ret_graph;
  }

  /** @brief External edges are reconnected to the vertices that kept the index
   * of their old endpoint. */
  ReconstructEdgesFunction reconstruct_edges_function() {
    return
        [*this](
            const std::vector<EdgeReplacementStruct> &external_incoming_edges,
            const std::vector<EdgeReplacementStruct> &external_outgoing_edges,
            const std::vector<Vertex> &, const std::vector<Vertex> &,
            BaseLayerJobGraphType &graph) {
          for (auto &[src, _old_trg, new_trg, edge_properties] :
               external_incoming_edges)
            b::add_edge(src, new_trg, edge_properties, graph);
          for (auto &[trg, _old_src, new_src, edge_properties] :
               external_outgoing_edges)
            b::add_edge(new_src, trg, edge_properties, graph);
        };
  }
};

namespace split_wide_mm_cluster_register {

std::shared_ptr<SplitWideMMClusterIsomorphism>
split_wide_mm_cluster_isomorphism(int num_clusters, bool split_bias_act,
                                  const ClusterCatOp &cat_op) {
  if (num_clusters <= 0)
    throw errors::Runtime(std::format(
        "split_wide_mm_cluster: num_clusters must be positive, got {}",
        num_clusters));
  return std::make_shared<SplitWideMMClusterIsomorphism>(
      mm_graph("trace_ops::dense_layer"), num_clusters, split_bias_act, cat_op);
}

isoFunctionSignature ret_isomorphism = [](const py::kwargs &kwargs) {
  if (!kwargs.contains("split_bias_act"))
    throw errors::Key(
        "split_wide_mm_cluster requires the argument 'split_bias_act'");
  if (!kwargs.contains("system"))
    throw errors::Key("split_wide_mm_cluster requires the argument 'system'");

  const auto &system = kwargs["system"].cast<const System &>();
  const int num_clusters = kwargs.contains("num_clusters")
                               ? kwargs["num_clusters"].cast<int>()
                               : count_cluster_vmm_resources(system);
  return split_wide_mm_cluster_isomorphism(
      num_clusters, kwargs["split_bias_act"].cast<bool>(),
      find_cluster_cat_op(system));
};

REGISTER_ISOMORPHISM("split_wide_mm_cluster")
} // namespace split_wide_mm_cluster_register
