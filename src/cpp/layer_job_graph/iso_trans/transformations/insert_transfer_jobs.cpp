/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file insert_transfer_jobs.cpp
 * @brief Implementation of transfer job insertion transformation for data movement between placed jobs.
 *
 * This file implements the insert_transfer_jobs transformation which analyzes the layer job graph
 * to identify jobs placed on different hardware resources and inserts TransferJob nodes to represent
 * the data movement required between them. The transformation handles complex routing scenarios
 * including multi-hop paths, staging points, and broadcast/gather patterns.
 *
 * Key components:
 * - insert_transfers(): Core function that creates transfer jobs along a path
 * - InsertTransfersHelper: Helper class managing the insertion and merging logic
 * - merge_inserted_transfers(): Optimizes redundant transfers in broadcast/gather patterns
 *
 * @note The transformation is complex and still under active development. The descriptions in
 * this file are probably not totally accurate.
 *
 * @see TransferJob
 * @see InterconnectEdge
 * @see ResourceNode
 */

#include <spdlog/spdlog.h>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/detail/adjacency_list.hpp>
#include <boost/graph/filtered_graph.hpp>
#include <boost/range/iterator_range_core.hpp>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <vector>
#include "../../../jobs/job.h"
#include "../../../layer_job_graph/placement.h"
#include "../../../system/resource_node.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

using Vertex = LayerJobGraphType::VertexDescriptor;
using Edge = LayerJobGraphType::EdgeDescriptor;

/**
 * @brief Inserts one or more transfer jobs to represent data communication between compute jobs.
 *
 * This function analyzes the source and target jobs to determine their resource placement,
 * computes the minimum-hop path through the system interconnect graph, and creates one or
 * more TransferJob nodes to represent the data movement. Multiple transfer jobs may be
 * created if staging points exist along the path.
 *
 * The function handles:
 * - Multi-dimensional tensor size calculation for transfer width
 * - Minimum-hop path finding between source and target resources
 * - Staging point detection to split transfers into multiple jobs
 * - Scheduling dependency type propagation through the transfer chain
 *
 * @param graph Layer job graph to modify (in-place).
 * @param system_graph System resource graph defining hardware topology.
 * @param src Source job whose output data is being transferred.
 * @param trg Target job that will consume the transferred data.
 * @param insert_point Edge in the layer job graph where transfers should be inserted.
 *
 * @note The minimum-hop path decision should be customizable when other routing
 *       optimizations are integrated.
 * @note Assumes multi-dimensional data is contiguous; a more generalized solution
 *       should be implemented for non-contiguous layouts.
 *
 * @see TransferJob
 * @see get_min_hop_path()
 * @see InterconnectEdge::staging()
 */
void insert_transfers(BaseLayerJobGraphType& graph, const ResourceExtendedSubGraph::GraphType& system_graph, std::shared_ptr<Job> src,
                      std::shared_ptr<Job> trg, Edge insert_point) {
  // Get the size of the data to be transmitted. Implicit assumption that multi-dimensional data is contiguous, but in the long
  // run a more generalized solulion should be implemented.
  // We get the sizes from the insert point, as it may be a slice that follows the source tensor.
  auto source_after_slice = std::dynamic_pointer_cast<VirtualNode>(graph[boost::source(insert_point, graph)]);
  const auto& tensor_size = source_after_slice->tensorSizes(0);
  SymDim data_width(1);
  for (const SymDim& dim : tensor_size)
    data_width = data_width * dim;

  std::shared_ptr<ResourceNode> source_resource = src->resource();
  std::shared_ptr<ResourceNode> target_resource = trg->resource();

  auto source_id = get_vertex_by_path(source_resource->parent()->getResourcePath(), system_graph);
  auto target_id = get_vertex_by_path(target_resource->parent()->getResourcePath(), system_graph);
  std::vector<SystemVertex> vertices = get_min_hop_path(source_id, target_id, system_graph);  // this is to be optimized later
  auto [interconnects, resource_nodes] = get_resources_by_path(vertices, system_graph);

  if (interconnects.empty()) {
    // Goes to same resource.
    return;
  }

  LayerJobGraph::VertexDescriptor previous_v = b::source(insert_point, graph);  // Initialize start of chain to source job vertex
  auto edge = std::static_pointer_cast<Dependency>(graph[insert_point]);
  // Adopt the dependency type of the original edge for the start of the chain
  SchedulingDependencyType previous_scheduling_dependency_type = edge->schedulingDependencyType();
  std::vector<std::shared_ptr<InterconnectEdge>> interconnects_for_job;
  std::vector<std::shared_ptr<ResourceNode>> resource_nodes_for_job;
  auto src_args = src->inputArguments();
  auto trg_args = trg->inputArguments();
  bool propagate_dont_split = src_args.contains("batching") && src_args.at("batching").type() == "dont_split" &&
                              trg_args.contains("batching") && trg_args.at("batching").type() == "dont_split";
  for (auto& interconnect : interconnects) {
    interconnects_for_job.push_back(interconnect);
    resource_nodes_for_job.push_back(interconnect->prev_resource());
    if (interconnect->staging() ||
        interconnect->next_resource() ==
            target_resource
                ->parent()) {  // we can establish the transfer job as this interconnect allows staging or this is the last interconnect
      resource_nodes_for_job.push_back(interconnect->next_resource());
      std::string mapping = std::format("{}_{}", interconnects_for_job[0]->prev_resource()->getResourcePath(),
                                        interconnect->next_resource()->getResourcePath());
      std::ranges::replace(mapping, '.', '-');  // Replace . with - to not break .dot file creation
      std::shared_ptr<Job> new_transfer_job = std::make_shared<TransferJob>(-1, mapping, data_width, interconnects_for_job,
                                                                            resource_nodes_for_job, source_after_slice->tensorSizes());
      if (propagate_dont_split)
        new_transfer_job->inputArgument("batching", false) = argument("dont_split", true);
      Vertex new_v = b::add_vertex(new_transfer_job, graph);
      b::add_edge(previous_v, new_v, std::make_shared<Dependency>(-1, "self", true, previous_scheduling_dependency_type), graph);
      previous_scheduling_dependency_type = interconnect->followingEdgeType();
      previous_v = new_v;
      interconnects_for_job.clear();
      resource_nodes_for_job.clear();
    }
  }
  // Connect the last transfer job to the destination and remove the original edge between the source and target jobs
  auto edge_properties = std::static_pointer_cast<Dependency>(graph[insert_point]);
  edge_properties->schedulingDependencyType(previous_scheduling_dependency_type);
  b::add_edge(previous_v, b::target(insert_point, graph), std::move(edge_properties), graph);
  b::remove_edge(b::source(insert_point, graph), b::target(insert_point, graph), graph);
}

/**
 * @brief Helper class for managing transfer job insertion and optimization.
 *
 * This class encapsulates the logic for traversing the layer job graph to identify
 * where transfer jobs are needed, inserting them, and then optimizing redundant
 * transfers in broadcast and gather patterns.
 *
 * The helper maintains references to the layer job graph and system specification,
 * and provides methods for:
 * - Traversing virtual ops to find source/target jobs
 * - Checking resource compatibility along paths
 * - Inserting transfer jobs at appropriate points
 * - Merging overlapping transfers in broadcast/gather scenarios
 */
struct InsertTransfersHelper {
  LayerJobGraph& lj_graph;       ///< Reference to the layer job graph being transformed
  BaseLayerJobGraphType& graph;  ///< Reference to the underlying Boost graph
  const System& system;          ///< Reference to the hardware system specification

  /**
   * @brief Constructs a helper for the given graph and system.
   *
   * @param graph Layer job graph to transform.
   * @param system Hardware system specification.
   */
  InsertTransfersHelper(LayerJobGraph& graph, const System& system) : lj_graph(graph), graph(graph.graph()), system(system) {}

  /**
   * @brief Handles transfer insertion for all inputs to a single job.
   *
   * @param jobVertex Vertex descriptor of the target job.
   * @return true if any transfers were inserted, false otherwise.
   * (Not actually true; may not insert transfer jobs and still return true :))
   */
  bool handle_transfers_to_1_job(Vertex jobVertex);

  /**
   * @brief Follows an edge to insert a transfer job if needed. This will be called
   * recursively from one job up its dependency chain until another job is found
   * or a stopping condition is met.
   *
   * @param sourceVx Source vertex to trace back from.
   * @param targetJob Target job that needs the data.
   * @param transfer_insert_point Edge where the transfer should be inserted.
   */
  void follow_edge_for_transfer(Vertex sourceVx, std::shared_ptr<Job> targetJob, LayerJobGraph::EdgeDescriptor transfer_insert_point);

  /**
   * @brief Follows an edge to check if the target resource matches expectations.
   *
   * Currently this isn't being used, along with follow_all_successor_edges.
   *
   * @param targetVx Target vertex to check.
   * @param targetJob Expected target job with resource.
   * @return true if resources are compatible, false otherwise.
   */
  bool follow_edge_for_resource_check(Vertex targetVx, std::shared_ptr<Job> targetJob);

  /**
   * @brief Follows all predecessor edges to insert transfers as needed.
   * Called if a node in a job dependency chain has multiple predecessors, and
   * will call follow_edge_for_transfer on each of those predecessors if the
   * edge is a DataDependency edge.
   *
   * @param vx Vertex whose predecessors should be processed.
   * @param targetJob Target job that needs the data.
   */
  void follow_all_pred_edges(Vertex vx, std::shared_ptr<Job> targetJob);

  /**
   * @brief Follows all successor edges to check resource compatibility.
   *
   * Currently this isn't being used, along with follow_edge_for_resource_check.
   *
   * @param vx Vertex whose successors should be checked.
   * @param targetJob Expected target job with resource.
   * @return true if all successors are compatible, false otherwise.
   */
  bool follow_all_successor_edges(Vertex vx, std::shared_ptr<Job> targetJob);

  /**
   * @brief Merges redundant transfer jobs in broadcast and gather patterns.
   *
   * This method identifies common transfer sequences in broadcast (one-to-many)
   * and gather (many-to-one) patterns and merges them to reduce redundancy.
   */
  void merge_inserted_transfers();

  /**
   * @brief Collects transfer jobs in a branch by traversing up or down.
   *
   * @param vx Starting vertex (must be a TransferJob).
   * @param up If true, traverse predecessors; if false, traverse successors.
   * @return Vector of transfer job vertices in the branch.
   */
  std::vector<Vertex> get_transfers_in_branch(Vertex vx, bool up);

  /**
   * @brief Merges overlapping transfer sequences across multiple branches.
   *
   * This method identifies common prefixes in transfer sequences and merges
   * them to eliminate redundant data movement. It recursively processes
   * divergent paths to maximize sharing.
   *
   * @param transfer_branches Vector of transfer job sequences to merge.
   */
  void merge_overlapping_transfers(std::vector<std::vector<Vertex>>& transfer_branches);
};

/**
 * @brief Set of virtual operations that can be traversed when finding source/target jobs.
 *
 * These operations have exactly one input, no placement, and represent data transformations
 * that don't require separate hardware resources. They can be traversed when tracing paths
 * between compute jobs to insert transfers.
 *
 * @note The list is fixed in the source. A virtual op that is not listed ends the path search for its branch (no
 *       transfer is inserted through it and a debug message is logged), so ops that appear between placed jobs must be
 *       added here.
 */
static const std::set<std::string> virtual_ops{
    "aten::slice.Tensor",       "aten::slice",        "aten::reshape",          "aten::transpose", "aten::_to_copy",
    "aten::flatten.using_ints", "trace_ops::getitem", "aten::split_with_sizes", "aten::alias",     "aten::cat"};

/**
 * @brief Eagerly collects all predecessors of a vertex.
 *
 * This function collects predecessors into a vector before any graph modifications
 * occur, since modifying the graph invalidates edge iterators.
 *
 * @param graph The layer job graph.
 * @param vx Vertex whose predecessors to collect.
 * @return Vector of predecessor vertex descriptors.
 */
static std::vector<Vertex> predecessors_eager(const BaseLayerJobGraphType& graph, Vertex vx) {
  std::vector<Vertex> predecessors;
  predecessors.reserve(boost::in_degree(vx, graph));
  for (auto in_edge : boost::make_iterator_range(boost::in_edges(vx, graph)))
    predecessors.push_back(boost::source(in_edge, graph));
  return predecessors;
}

bool InsertTransfersHelper::follow_all_successor_edges(Vertex vx, std::shared_ptr<Job> targetJob) {

  // We don't modify anything inside the below loop, so can iterate over successor edges directly
  for (auto out_edge : boost::make_iterator_range(boost::out_edges(vx, graph))) {
    auto edge = std::static_pointer_cast<Dependency>(graph[out_edge]);
    if (!edge->hasDataDependency())
      continue;
    auto successor = boost::target(out_edge, graph);
    if (!follow_edge_for_resource_check(successor, targetJob))
      return false;
  }
  return true;
}

void InsertTransfersHelper::follow_all_pred_edges(Vertex vx, std::shared_ptr<Job> targetJob) {

  // Since inside the loop we replace edges, this invalidates the whole in_edges iterator,
  // it may spew garbage on future iterations. So we accumulate the predecessors before
  // making modifications.
  for (Vertex pred : predecessors_eager(graph, vx)) {
    auto [in_edge, found] = boost::edge(pred, vx, graph);
    assert(found);
    auto edge = std::static_pointer_cast<Dependency>(graph[in_edge]);
    if (!edge->hasDataDependency())
      continue;
    follow_edge_for_transfer(pred, targetJob, in_edge);
  }
}

/// From a vertex, follow the output edges until you find a Job with a resource. Check that this resource
/// is the same as the original job's resource. Bail if you find a TransferJob or unknown ops.
bool InsertTransfersHelper::follow_edge_for_resource_check(Vertex targetVx, std::shared_ptr<Job> targetJob) {
  auto node = std::dynamic_pointer_cast<VirtualNode>(graph[targetVx]);

  if (std::dynamic_pointer_cast<TransferJob>(node)) {
    // This path already has a transfer. TODO make sure the transfer is for the same target resource I guess.
    return false;
  }

  if (auto other_target_job = std::dynamic_pointer_cast<Job>(node)) {
    // We found another target job that has the same resource as the original target job
    return other_target_job->resource()->parent() == targetJob->resource()->parent();
  }

  if (auto io_node = std::dynamic_pointer_cast<GlobalIOLayer>(node)) {
    // This path ends on an IO node.
    // TODO This is where, maybe, we could insert a node to represent io transfers.
    // But Io nodes have no associated resource so this needs more design work to
    // find out how we want to handle this. For now, return true since it is not clear
    // where the data should "exit" so be optimistic
    return true;
  }

  if (virtual_ops.contains(node->opName())) {
    // Continue down the successor path(s)
    return follow_all_successor_edges(targetVx, targetJob);
  } else {
    // abandon, we cannot handle this yet.
    spdlog::debug("Cannot handle op {} #{} mapped to {}", node->opName(), node->id(), node->mapping());
    return false;
  }
}

/// From a vertex, follow the input edges until you find a Job with a resource. Bail
/// if you find a TransferJob or unknown ops.
void InsertTransfersHelper::follow_edge_for_transfer(Vertex sourceVx, std::shared_ptr<Job> targetJob, Edge transfer_insert_point) {

  std::shared_ptr<Job> source_job = nullptr;

  while (true) {
    auto node = std::dynamic_pointer_cast<VirtualNode>(graph[sourceVx]);

    if (std::dynamic_pointer_cast<TransferJob>(node)) {
      // This path already has a transfer. TODO make sure the transfer is for the same target resource I guess.
      return;
    }

    if ((source_job = std::dynamic_pointer_cast<Job>(node))) {
      // found our source job.
      break;
    }

    if (auto io_node = std::dynamic_pointer_cast<GlobalIOLayer>(node)) {
      // This path ends on an IO node.
      // TODO This is where, maybe, we could insert a node to represent io transfers.
      //  But Io nodes have no associated resource so this needs more design work to
      //  find out how we want to handle this.
      return;
    }

    if (virtual_ops.contains(node->opName())) {
      // in this case just go look for the resource in their predecessor
      auto [begin, end] = boost::in_edges(sourceVx, graph);
      if (begin == end) {
        spdlog::error("no input for a slice");
        return;
      }
      if (boost::in_degree(sourceVx, graph) > 1) {
        // A virtual op with multiple inputs. If it has a single consumer it is
        // a genuine merge (e.g. aten::cat): re-root the insertion at its
        // per-input edges. If it fans out, those input edges are shared across
        // consumers, and re-rooting lets the first consumer steal the shared
        // edge, leaving the rest with no transfer. So on fan-out, keep the
        // original per-target insertion point and continue the up-walk along
        // the single data-bearing predecessor, ignoring IO/symbolic inputs.
        if (boost::out_degree(sourceVx, graph) == 1) {
          follow_all_pred_edges(sourceVx, targetJob);
          return;
        }
        std::vector<Vertex> data_preds;
        for (Vertex pred : predecessors_eager(graph, sourceVx)) {
          auto [pred_edge, found] = boost::edge(pred, sourceVx, graph);
          assert(found);
          auto pred_dep = std::static_pointer_cast<Dependency>(graph[pred_edge]);
          if (!pred_dep->hasDataDependency())
            continue;
          if (std::dynamic_pointer_cast<GlobalIOLayer>(graph[pred]))
            continue;  // symbolic-shape / IO side input: needs no transfer
          data_preds.push_back(pred);
        }
        if (data_preds.size() != 1) {
          spdlog::debug("insert_transfers: fan-out virtual op {} #{} has {} data inputs, falling back", node->opName(), node->id(),
                        data_preds.size());
          follow_all_pred_edges(sourceVx, targetJob);
          return;
        }
        sourceVx = data_preds[0];
        continue;
      }
      sourceVx = boost::source(*begin, graph);
    }

    else {
      // abandon, we cannot handle this yet.
      spdlog::debug("Cannot handle op {} #{} mapped to {}", node->opName(), node->id(), node->mapping());
      return;
    }
  }

  if (source_job && !std::dynamic_pointer_cast<TransferJob>(source_job)) {
    spdlog::trace("Adding transfer between job {} ({}) and {} ({}) at edge ({} -> {})", source_job->id(), source_job->resource()->name(),
                  targetJob->id(), targetJob->resource()->name(), boost::source(transfer_insert_point, graph),
                  boost::target(transfer_insert_point, graph));
    insert_transfers(graph, system.graph()->graph(), source_job, targetJob, transfer_insert_point);
  }
}

bool InsertTransfersHelper::handle_transfers_to_1_job(Vertex jobVertex) {
  // We matched a job. Look at all the inputs to insert transfer jobs from the inputs to this job.
  const auto job = std::dynamic_pointer_cast<Job>(graph[jobVertex]);
  if (!job)
    return false;
  if (!job->resource()) {
    spdlog::trace("Cannot insert transfers for job {} #{} that has no placement", job->mapping(), job->id());
    return false;
  }

  follow_all_pred_edges(jobVertex, job);
  return true;
}

std::vector<Vertex> InsertTransfersHelper::get_transfers_in_branch(Vertex vx, bool up) {

  std::vector<Vertex> transfer_jobs;
  while (std::dynamic_pointer_cast<TransferJob>(graph[vx])) {
    transfer_jobs.push_back(vx);

    if (up) {  // go upwards to find other transfers (in gather)
      auto [begin, end] = boost::in_edges(vx, graph);
      if (begin == end) {
        spdlog::error("transfer job out of nowhere");
        return transfer_jobs;
      }
      vx = boost::source(*begin, graph);
    } else {  // go downwards to find other transfers (in broadcast)
      auto [begin, end] = boost::out_edges(vx, graph);
      if (begin == end) {
        spdlog::error("transfer job out of nowhere");
        return transfer_jobs;
      }
      vx = boost::target(*begin, graph);
    }
  }
  return transfer_jobs;
}

void InsertTransfersHelper::merge_overlapping_transfers(std::vector<std::vector<Vertex>>& transfer_branches) {
  if (transfer_branches.empty() || transfer_branches[0].empty())
    return;

  // Memoize transferEncoding() — recursive string-format up the resource tree, called repeatedly per vertex.
  std::unordered_map<Vertex, std::string> encoding_cache;
  auto encoding_of = [&](Vertex v) -> const std::string& {
    auto it = encoding_cache.find(v);
    if (it != encoding_cache.end())
      return it->second;
    auto job = std::dynamic_pointer_cast<TransferJob>(graph[v]);
    return encoding_cache.emplace(v, job->transferEncoding()).first->second;
  };

  int min_transfer_sequence = std::numeric_limits<int>::max();
  for (const auto& branch : transfer_branches) {
    if (branch.size() < static_cast<size_t>(min_transfer_sequence))
      min_transfer_sequence = static_cast<int>(branch.size());
  }
  // Index of when the paths diverge.
  int divergence = 0;
  bool diverged = false;
  for (int i = 0; i < min_transfer_sequence; i++) {
    const std::string& transfer_encoding = encoding_of(transfer_branches[0][i]);
    for (const auto& branch : transfer_branches) {
      if (transfer_encoding != encoding_of(branch[i])) {
        diverged = true;
        break;  // stop scanning remaining branches once divergence is established
      }
    }
    if (diverged) {
      divergence = i;
      break;
    }
  }
  if (!diverged) {
    // spdlog::warn("Never diverged. How to handle this??");
    return;
  }
  if (divergence == 0)  // If we diverge immediately, nothing to to merge
    return;
  for (size_t i = 1; i < transfer_branches.size(); i++) {
    const auto& branch = transfer_branches[i];
    ghl::update_edge_source(branch[divergence - 1], transfer_branches[0][divergence - 1], branch[divergence], graph);
    for (int j = 0; j < divergence; j++) {
      b::clear_vertex(branch[j], graph);
    }
  }
  // Starting at the divergence point, see if there are any subgroups of branchs that can be
  // further merged
  std::map<std::string, std::vector<std::vector<Vertex>>> corresponding_vertices;
  for (const auto& branch : transfer_branches) {
    const std::string& transfer_encoding = encoding_of(branch[divergence]);
    corresponding_vertices[transfer_encoding].emplace_back(branch.begin() + divergence, branch.end());
  }
  for (auto& [transfer_encoding, remaining_vertices] : corresponding_vertices) {
    if (remaining_vertices.size() > 1)
      merge_overlapping_transfers(remaining_vertices);
  }
  return;
}

void InsertTransfersHelper::merge_inserted_transfers() {

  for (auto vx : boost::make_iterator_range(boost::vertices(graph))) {
    // we are topologically checking for now, we may need to separate by the op type in the future
    // in cat, we need to update the tensor sizes for instance
    // gather (Disabled because it is not trusted)
    if (boost::in_degree(vx, graph) > 1 && boost::out_degree(vx, graph) == 1) {
      //   auto out_edge = *b::out_edges(vx, graph).first;
      //   if (auto edge = std::dynamic_pointer_cast<Dependency>(graph[out_edge]); !edge->hasDataDependency())
      //     continue;
      //   std::vector<std::vector<Vertex>> transfer_branches;
      //   for (auto in_edge : boost::make_iterator_range(boost::in_edges(vx, graph))) {
      //     auto edge = std::dynamic_pointer_cast<Dependency>(graph[in_edge]);
      //     if (!edge->hasDataDependency())
      //       continue;
      //     auto pred = boost::source(in_edge, graph);
      //     auto transfer_jobs = get_transfers_in_branch(pred, true);
      //     transfer_branches.push_back(transfer_jobs);
      //   }
      //   merge_overlapping_transfers(transfer_branches);
    }

    // broadcast (Right now only if the immediate next jobs are transfer jobs).
    // Classified purely by fan-out: the fan-out node may carry extra non-data /
    // IO in-edges (e.g. a reshape with a symbolic shape input), so this must
    // not be gated on in_degree == 1.
    if (boost::out_degree(vx, graph) > 1) {
      std::vector<std::vector<Vertex>> transfer_branches;
      for (auto out_edge : boost::make_iterator_range(boost::out_edges(vx, graph))) {
        auto edge = std::static_pointer_cast<Dependency>(graph[out_edge]);
        if (!edge->hasDataDependency())
          continue;
        auto pred = boost::target(out_edge, graph);
        if (!std::dynamic_pointer_cast<TransferJob>(graph[pred]))
          continue;  // skip non-transfer successors; do not abort the entire fan-out scan
        auto transfer_jobs = get_transfers_in_branch(pred, false);
        transfer_branches.push_back(transfer_jobs);
      }
      merge_overlapping_transfers(transfer_branches);
    }
    // the other situations do not need a merge
  }

  // Compact the graph in one O(V+E) pass instead of calling remove_vertex per
  // orphan. With adjacency_list<vecS,vecS,bidirectionalS>, each remove_vertex is
  // O(V+E) (vector shift of vertex storage + descriptor patching across every
  // remaining edge list), so the per-vertex loop was O(N*(V+E)).
  bool any_orphans = false;
  for (auto vx : boost::make_iterator_range(boost::vertices(graph))) {
    if (boost::in_degree(vx, graph) == 0 && boost::out_degree(vx, graph) == 0) {
      any_orphans = true;
      break;
    }
  }
  if (!any_orphans)
    return;

  using GraphTraits = boost::graph_traits<LayerJobGraph::GraphType>;
  LayerJobGraph::GraphType compact;
  std::vector<Vertex> remap(boost::num_vertices(graph), GraphTraits::null_vertex());
  for (auto vx : boost::make_iterator_range(boost::vertices(graph))) {
    if (boost::in_degree(vx, graph) == 0 && boost::out_degree(vx, graph) == 0)
      continue;
    remap[vx] = b::add_vertex(graph[vx], compact);
  }
  for (auto e : boost::make_iterator_range(boost::edges(graph))) {
    auto s = remap[boost::source(e, graph)];
    auto t = remap[boost::target(e, graph)];
    b::add_edge(s, t, graph[e], compact);
  }
  graph.swap(compact);
}

/**
 * @brief Transformation function that inserts transfer jobs for data movement between placed jobs.
 *
 * This transformation analyzes the layer job graph to identify jobs that are placed on
 * different hardware resources and inserts TransferJob nodes to represent the required
 * data movement. The transformation:
 *
 * 1. Identifies all non-transfer jobs in the graph
 * 2. For each job, examines its inputs to determine if transfers are needed
 * 3. Inserts transfer jobs along minimum-hop paths through the interconnect fabric
 * 4. Merges redundant transfers in broadcast and gather patterns
 * 5. Performs topological sorting to maintain graph consistency
 *
 * @par Required kwargs
 * - `layer_job_graph`: LayerJobGraph to transform
 * - `system`: System object defining hardware architecture and interconnect topology
 *
 * @par Transformation Behavior
 * The transformation modifies the graph in-place by:
 * - Adding TransferJob vertices for data movement
 * - Updating edges to route through transfer jobs
 * - Removing redundant transfers in broadcast/gather scenarios
 * - Preserving scheduling dependency types through transfer chains
 *
 * @par Example Usage
 * Typically invoked via transformation pipeline YAML:
 * @code
 * - apply_transformation:
 *     import: tracesim.trace_bindings
 *     arguments:
 *       - layer_job_graph
 *       - "insert_transfer_jobs"
 *       - system: system
 * @endcode
 *
 * @note This transformation should be applied after job placement but before scheduling.
 * @note The transformation is complex and still under active development. The descriptions in
 * this file are probably not totally accurate.
 *
 * @see InsertTransfersHelper
 * @see insert_transfers()
 * @see TransferJob
 */
transformationFunctionSignature insert_transfer_jobs = [](const py::kwargs& kwargs) {
  LayerJobGraph& graph = kwargs["layer_job_graph"].cast<LayerJobGraph&>();
  System& system = kwargs["system"].cast<System&>();
  bool anyMatched = false;

  InsertTransfersHelper helper(graph, system);
  std::vector<Vertex> jobs;
  for (auto vx : boost::make_iterator_range(boost::vertices(graph.graph()))) {
    if (std::dynamic_pointer_cast<Job>(graph[vx]) && !std::dynamic_pointer_cast<TransferJob>(graph[vx])) {
      jobs.push_back(vx);
    }
  }
  for (auto vx : jobs) {
    anyMatched |= helper.handle_transfers_to_1_job(vx);
  }

  if (anyMatched)
    graph.topological_sort_longest_path();
  // if (spdlog::should_log(spdlog::level::trace))
  //   graph.write_graph("debug/before_transfers_merged");

  helper.merge_inserted_transfers();

  graph.topological_sort_longest_path();

  // if (spdlog::should_log(spdlog::level::trace))
  //   graph.write_graph("debug/done_inserting_transfers");
};

namespace {
REGISTER_TRANSFORMATION("insert_transfer_jobs", insert_transfer_jobs)
}  // namespace
