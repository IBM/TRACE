/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file cluster_split.h
 * @brief Helpers shared by the cluster-level split of wide matrix
 * multiplications.
 *
 * The split_wide_mm_cluster isomorphism distributes the output columns of a
 * wide `cluster_vmm` job over several slices, one `cluster_vmm` job per slice.
 * Elementwise jobs that directly follow the matrix multiplication and run on
 * the same cluster (`cluster_silu`, `cluster_mul`) are split together with it.
 * These helpers identify those jobs and build the weight slices.
 *
 * @see split_wide_mm_cluster.cpp
 */

#ifndef CLUSTER_SPLIT_H
#define CLUSTER_SPLIT_H

#include "../../../layer_job_graph_types.h"
#include "mm.h"
#include <optional>
#include <string>
#include <vector>

class VirtualNode;

/** @brief Vertex of the matrix multiplication in the pattern graph returned by
 * mm_graph(). */
constexpr Vertex kMmPatternVertex = 2;

/**
 * @struct ClusterSplitRoles
 * @brief Role of every vertex of a matched sub-graph in the cluster split.
 */
struct ClusterSplitRoles {
  Vertex mm = ULONG_MAX;     ///< The `cluster_vmm` dense layer.
  Vertex input = ULONG_MAX;  ///< Source of the activations (edge tag "self").
  Vertex weight = ULONG_MAX; ///< Source of the weights (edge tag "mat2").
  Vertex tail = ULONG_MAX;   ///< Last bound vertex, the only one with consumers
                             ///< outside of `bound`.
  std::vector<Vertex>
      bound; ///< `mm` followed by the nodes that are split together with it.
  std::vector<Vertex> leaves; ///< Consumers of `tail`; they are not split and
                              ///< are fed by the concatenation.
};

/**
 * @brief Returns true for jobs that are split together with the preceding
 * `cluster_vmm`.
 * @param mapping Job mapping (system op name).
 */
bool is_cluster_bound_op(const std::string &mapping);

/**
 * @brief Collects the matrix multiplication and the nodes bound to it.
 *
 * Breadth-first search from the matrix multiplication. Jobs whose mapping is
 * accepted by is_cluster_bound_op() are bound. Virtual nodes are bound only if
 * a bound job follows them. The search stops at the first job that is not
 * bound, which can be another `cluster_vmm`.
 *
 * @param graph Graph containing the matrix multiplication.
 * @param mm_vertex Vertex of the matrix multiplication.
 * @return `mm_vertex` followed by the bound vertices in discovery order.
 */
std::vector<Vertex> collect_bound_vertices(const BaseLayerJobGraphType &graph,
                                           Vertex mm_vertex);

/**
 * @brief Finds the single vertex of `bound` that feeds vertices outside of
 * `bound`.
 *
 * @param graph Graph containing the vertices.
 * @param bound Vertices returned by collect_bound_vertices().
 * @param[out] leaves Vertices outside of `bound` that consume the tail.
 * @return The tail vertex.
 * @throws errors::Runtime If zero or several bound vertices have consumers
 * outside of `bound`.
 */
Vertex find_bound_tail(const BaseLayerJobGraphType &graph,
                       const std::vector<Vertex> &bound,
                       std::vector<Vertex> &leaves);

/**
 * @brief Identifies the roles of the vertices in the sub-graph of a matched
 * isomorphism.
 *
 * @param graph Sub-graph produced by apply_isomorphism_to_graph() after
 * specialization. Vertex kMmPatternVertex is the matrix multiplication.
 * @return The vertex roles.
 * @throws errors::Runtime If the sub-graph does not have the expected
 * structure.
 */
ClusterSplitRoles
identify_cluster_split_roles(const BaseLayerJobGraphType &graph);

/**
 * @brief Divides the last dimension of every tensor of a node by `n_splits`.
 *
 * Also updates the `shape` argument of `aten::reshape` and the `split_size`
 * argument of `aten::split`.
 *
 * @throws errors::Runtime If a dimension is not divisible by `n_splits`.
 */
void scale_cluster_node(VirtualNode &node, int n_splits);

/**
 * @brief Computes slice row counts distributing any remainder across the first
 * `total % n_splits` slices.
 *
 * @param total Total number of rows.
 * @param n_splits Number of slices.
 * @return Vector of length `n_splits` containing the row count for each slice.
 */
std::vector<int> compute_split_sizes(int total, int n_splits);

/**
 * @brief Creates a slice of the weight rows: `aten::slice.Tensor(weight, dim=0,
 * start, start + rows)`.
 *
 * @param start First row of the slice.
 * @param rows Number of rows of the slice.
 * @param columns Number of columns of the weights.
 * @param batch_index Batch index to attach to the slice, if any.
 */
std::shared_ptr<VirtualNode> make_weight_slice(int start, int rows, int columns,
                                               std::optional<int> batch_index);

/**
 * @brief Adds nodes that reorder the weight rows so that each of `n_splits`
 * slices holds one block of each half.
 *
 * Used when the bound nodes split the output into two halves (gate and up
 * projections). The rows are cut into `2 * n_splits` blocks that are
 * concatenated in the order half0[0], half1[0], half0[1], half1[1], ...
 *
 * @param graph Graph to extend.
 * @param weight_vertex Vertex producing the weights.
 * @param n_splits Number of slices.
 * @param rows Number of weight rows.
 * @param columns Number of weight columns.
 * @param batch_index Batch index to attach to the new nodes, if any.
 * @return The concatenation vertex that produces the reordered weights.
 */
Vertex add_interleaved_weights(BaseLayerJobGraphType &graph,
                               Vertex weight_vertex, int n_splits, int rows,
                               int columns, std::optional<int> batch_index);

#endif
