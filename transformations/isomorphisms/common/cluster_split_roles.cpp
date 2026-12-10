/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "../../../../jobs/job.h"
#include "../../../../layers/layer.h"
#include "../../../../utils/errors.h"
#include "../../../edge.h"
#include "../../../layer_job_graph.h"
#include "cluster_split.h"
#include <algorithm>
#include <format>
#include <queue>
#include <unordered_set>

namespace b = boost;

bool is_cluster_bound_op(const std::string &mapping) {
  return mapping == "cluster_silu" || mapping == "cluster_mul";
}

std::vector<Vertex> collect_bound_vertices(const BaseLayerJobGraphType &graph,
                                           Vertex mm_vertex) {
  std::vector<Vertex> bound{mm_vertex};
  std::vector<Vertex> pending_virtual;
  std::unordered_set<Vertex> discovered{mm_vertex};
  std::queue<Vertex> queue;
  queue.push(mm_vertex);
  while (!queue.empty()) {
    Vertex u = queue.front();
    queue.pop();
    for (auto e : b::make_iterator_range(b::out_edges(u, graph))) {
      Vertex target = b::target(e, graph);
      if (!discovered.insert(target).second)
        continue;
      if (auto job = std::dynamic_pointer_cast<Job>(graph[target])) {
        if (!is_cluster_bound_op(job->mapping()))
          return bound;
        bound.insert(bound.end(), pending_virtual.begin(),
                     pending_virtual.end());
        pending_virtual.clear();
        bound.push_back(target);
      } else {
        pending_virtual.push_back(target);
      }
      queue.push(target);
    }
  }
  return bound;
}

Vertex find_bound_tail(const BaseLayerJobGraphType &graph,
                       const std::vector<Vertex> &bound,
                       std::vector<Vertex> &leaves) {
  const std::unordered_set<Vertex> bound_set(bound.begin(), bound.end());
  Vertex tail = ULONG_MAX;
  for (Vertex v : bound) {
    std::vector<Vertex> outside;
    for (auto e : b::make_iterator_range(b::out_edges(v, graph)))
      if (!bound_set.contains(b::target(e, graph)))
        outside.push_back(b::target(e, graph));
    if (outside.empty())
      continue;
    if (tail != ULONG_MAX)
      throw errors::Runtime(
          std::format("split_wide_mm_cluster: vertices {} and {} both feed "
                      "nodes outside of the split chain",
                      tail, v));
    tail = v;
    leaves = std::move(outside);
  }
  if (tail == ULONG_MAX)
    throw errors::Runtime(
        "split_wide_mm_cluster: the split chain has no consumer");
  return tail;
}

ClusterSplitRoles
identify_cluster_split_roles(const BaseLayerJobGraphType &graph) {
  ClusterSplitRoles roles;
  roles.mm = kMmPatternVertex;
  for (auto e : b::make_iterator_range(b::in_edges(roles.mm, graph))) {
    const std::string &tag =
        std::static_pointer_cast<Dependency>(graph[e])->argumentTag();
    if (tag == "self")
      roles.input = b::source(e, graph);
    else if (tag == "mat2")
      roles.weight = b::source(e, graph);
  }
  if (roles.input == ULONG_MAX || roles.weight == ULONG_MAX)
    throw errors::Runtime("split_wide_mm_cluster: the matrix multiplication "
                          "needs 'self' and 'mat2' inputs");
  for (Vertex v : b::make_iterator_range(b::vertices(graph))) {
    if (v == roles.input || v == roles.weight)
      continue;
    (b::out_degree(v, graph) == 0 ? roles.leaves : roles.bound).push_back(v);
  }
  const std::unordered_set<Vertex> leaf_set(roles.leaves.begin(),
                                            roles.leaves.end());
  for (Vertex v : roles.bound)
    for (auto e : b::make_iterator_range(b::out_edges(v, graph)))
      if (leaf_set.contains(b::target(e, graph)))
        roles.tail = v;
  if (roles.tail == ULONG_MAX)
    throw errors::Runtime("split_wide_mm_cluster: could not find the last node "
                          "of the split chain");
  return roles;
}
