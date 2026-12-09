/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "SchedulingEdgesScheduler.h"
#include "../jobs/job.h"
#include "../layer_job_graph/edge.h"
#include "../system/op.h"
namespace b = boost;

/**
 * @class JobsVisitor
 * @brief Depth-first search visitor for collecting job vertices with data dependencies.
 *
 * This visitor is used with Boost's depth_first_visit to traverse the graph and collect
 * all Job vertices that are reachable via edges with data dependencies. It implements
 * custom coloring logic to control the traversal and ensure only relevant jobs are collected.
 *
 * @tparam G Graph type (can be normal or reverse graph)
 *
 * @par Traversal Behavior
 * - **tree_edge**: Collects Job vertices reached via data dependency edges
 * - **discover_vertex**: Marks successors of Job vertices as black to control traversal
 * - **finish_vertex**: Resets successor colors to white after processing
 *
 * @par Usage
 * Used by find_downstream_upstream_jobs() to identify upstream and downstream job dependencies.
 */
template <typename G>
class JobsVisitor : public b::default_dfs_visitor {
  using Vertex = typename b::graph_traits<G>::vertex_descriptor;
  using Edge = typename b::graph_traits<G>::edge_descriptor;
  Vertex starting_v_;                                  ///< Starting vertex for the traversal
  std::vector<Vertex>& jobs_;                          ///< Output vector to collect job vertices
  std::vector<boost::default_color_type>& color_map_;  ///< Color map for controlling traversal

 public:
  /**
   * @brief Called when a tree edge is discovered during traversal.
   *
   * Collects the target vertex if:
   * 1. The edge has a data dependency
   * 2. The target is a Job vertex
   *
   * @param e Edge being discovered
   * @param g Graph being traversed
   */
  void tree_edge(Edge e, const G& g) {
    Vertex target = b::target(e, g);
    if (!std::static_pointer_cast<Dependency>(g[e])->hasDataDependency())
      return;
    if (auto job = std::dynamic_pointer_cast<Job>(g[target])) {
      jobs_.push_back(target);
    }
  }

  /**
   * @brief Called when a vertex is first discovered during traversal.
   *
   * If the discovered vertex is a Job (and not the starting vertex), marks all its
   * successors as black to prevent further traversal through them. This controls
   * the depth of the search.
   *
   * @param v Vertex being discovered
   * @param g Graph being traversed
   */
  void discover_vertex(Vertex v, const G& g) {
    if (v == starting_v_)
      return;
    if (auto job = std::dynamic_pointer_cast<Job>(g[v]))
      for (Edge e : b::make_iterator_range(b::out_edges(v, g)))
        color_map_[b::target(e, g)] = b::black_color;
  }

  /**
   * @brief Called when a vertex is finished (all descendants processed).
   *
   * Resets the colors of successor vertices to white, allowing them to be revisited
   * in subsequent traversals. Skips the starting vertex.
   *
   * This is necessary if we have the following graph structure:
   * A->B->C
   *  \___/
   * where C is connected to A. Visiting B will prevent C from being visited along its
   * path, but we still want to find C by the shortcut path.
   *
   * @param v Vertex being finished
   * @param g Graph being traversed
   */
  void finish_vertex(Vertex v, const G& g) {
    if (v == starting_v_)
      return;
    for (Edge e : b::make_iterator_range(b::out_edges(v, g)))
      color_map_[b::target(e, g)] = b::white_color;
  }

  /**
   * @brief Constructs a JobsVisitor for the given starting vertex.
   *
   * @param starting_v Starting vertex for the traversal
   * @param jobs Output vector to collect job vertices
   * @param color_map Color map for controlling traversal
   */
  explicit JobsVisitor(Vertex starting_v, std::vector<Vertex>& jobs, std::vector<boost::default_color_type>& color_map)
      : starting_v_(starting_v), jobs_(jobs), color_map_(color_map) {}
};

/**
 * @brief Finds all downstream and upstream job vertices for a given vertex.
 *
 * Performs depth-first traversal in both forward and reverse directions to identify
 * all Job vertices that are reachable via data dependency edges. This is used by
 * SchedulingEdgesScheduler to build dependency maps for contention management.
 *
 * @param g Layer job graph to traverse
 * @param vertex Starting vertex
 * @return Pair of vectors: (downstream_jobs, upstream_jobs)
 *
 * @par Algorithm
 * 1. Forward traversal: Collect all downstream jobs reachable from vertex
 * 2. Reverse traversal: Collect all upstream jobs that can reach vertex
 * 3. Both traversals use JobsVisitor to filter for Job vertices with data dependencies
 *
 * @par Example
 * @code{.cpp}
 * auto [downstream, upstream] = find_downstream_upstream_jobs(graph, vertex_id);
 * std::cout << "Vertex " << vertex_id << " has " << downstream.size()
 *           << " downstream jobs and " << upstream.size() << " upstream jobs\n";
 * @endcode
 */
std::pair<std::vector<LayerJobGraph::VertexDescriptor>, std::vector<LayerJobGraph::VertexDescriptor>> find_downstream_upstream_jobs(
    const BaseLayerJobGraphType& g, LayerJobGraph::VertexDescriptor vertex) {

  std::vector<LayerJobGraph::VertexDescriptor> downstream_jobs;
  std::vector<LayerJobGraph::VertexDescriptor> upstream_jobs;
  b::reverse_graph<BaseLayerJobGraphType> r_g(g);
  std::vector<boost::default_color_type> color_map(boost::num_vertices(g));
  b::depth_first_visit(g, vertex, JobsVisitor<BaseLayerJobGraphType>(vertex, downstream_jobs, color_map),
                       boost::make_iterator_property_map(color_map.begin(), boost::get(boost::vertex_index, g), color_map[0]));
  std::fill(color_map.begin(), color_map.end(), b::white_color);
  b::depth_first_visit(r_g, vertex, JobsVisitor<b::reverse_graph<BaseLayerJobGraphType>>(vertex, upstream_jobs, color_map),
                       boost::make_iterator_property_map(color_map.begin(), boost::get(boost::vertex_index, g), color_map[0]));
  return std::make_pair(downstream_jobs, upstream_jobs);
}

void SchedulingEdgesScheduler::filter_upstream_jobs() {
  std::unordered_map<Vertex, std::vector<Vertex>> upstream_jobs_filtered_;
  for (auto& [v1, vertices] : upstream_jobs_) {
    if (transfer_cache_[v1]) {
      upstream_jobs_filtered_[v1] = vertices;
      continue;
    }
    bool to_add = true;
    auto parent_resource_1 = job_cache_[v1]->resource()->parent();
    for (auto& v2 : vertices) {
      if (transfer_cache_[v2]) {
        continue;
      }
      auto parent_resource_2 = job_cache_[v2]->resource()->parent();
      if (parent_resource_1 == parent_resource_2) {
        to_add = false;
        break;
      }
    }
    if (to_add)
      upstream_jobs_filtered_[v1] = vertices;
  }
  upstream_jobs_ = upstream_jobs_filtered_;
}

/**
 * @struct DependencyVertexFilter
 * @brief Vertex filter predicate for scheduling-edge-aware graph filtering.
 *
 * This filter is used with Boost filtered_graph to select only vertices that
 * have at least one incoming edge with an explicit scheduling dependency
 * (i.e., a scheduling dependency type other than UNSPECIFIED). It enables
 * connected-component analysis on the subgraph of jobs linked by scheduling
 * constraints.
 *
 * @par Usage
 * Used in schedule_impl() to identify clusters of jobs with atomic or
 * synchronous scheduling relationships.
 *
 * @see DependencyEdgeFilter
 * @see SchedulingDependencyType
 */
struct DependencyVertexFilter {
  using UndirectedGraphType = ghl::UndirectedGraph<VertexType, EdgeType>;
  const UndirectedGraphType* g_{};  ///< Pointer to the graph being filtered

  /**
   * @brief Default constructor.
   */
  explicit DependencyVertexFilter() = default;

  /**
   * @brief Constructs a filter for the given graph.
   *
   * @param g The graph to filter.
   */
  explicit DependencyVertexFilter(const UndirectedGraphType& g) : g_(&g) {}

  /**
   * @brief Determines whether a vertex should be included in the filtered graph.
   *
   * A vertex is included if it has at least one incoming edge with a
   * non-UNSPECIFIED scheduling dependency type.
   *
   * @param v Vertex descriptor to test.
   * @return True if the vertex has an incoming scheduling edge.
   */
  bool operator()(const UndirectedGraphType::vertex_descriptor& v) const {
    for (auto e : b::make_iterator_range(b::in_edges(v, *g_))) {
      if (std::static_pointer_cast<Dependency>((*g_)[e])->schedulingDependencyType() != SchedulingDependencyType::UNSPECIFIED)
        return true;
    }
    return false;
  }
};

/**
 * @struct DependencyEdgeFilter
 * @brief Edge filter predicate for scheduling-edge-aware graph filtering.
 *
 * This filter is used with Boost filtered_graph to select only edges that
 * represent explicit scheduling dependencies (i.e., edges with a scheduling
 * dependency type other than UNSPECIFIED). It enables connected-component
 * analysis on the subgraph of jobs linked by scheduling constraints.
 *
 * @par Usage
 * Used in schedule_impl() to identify clusters of jobs with atomic or
 * synchronous scheduling relationships.
 *
 * @see DependencyVertexFilter
 * @see SchedulingDependencyType
 */
struct DependencyEdgeFilter {
  using UndirectedGraphType = ghl::UndirectedGraph<VertexType, EdgeType>;
  const UndirectedGraphType* g_{};  ///< Pointer to the graph being filtered

  /**
   * @brief Default constructor.
   */
  explicit DependencyEdgeFilter() = default;

  /**
   * @brief Constructs a filter for the given graph.
   *
   * @param g The graph to filter.
   */
  explicit DependencyEdgeFilter(const UndirectedGraphType& g) : g_(&g) {}

  /**
   * @brief Determines whether an edge should be included in the filtered graph.
   *
   * @param e Edge descriptor to test.
   * @return True if the edge has a non-UNSPECIFIED scheduling dependency type.
   */
  bool operator()(const UndirectedGraphType::edge_descriptor& e) const {
    return std::static_pointer_cast<Dependency>((*g_)[e])->schedulingDependencyType() != SchedulingDependencyType::UNSPECIFIED;
  }
};

/**
 * @brief Counts the number of input edges from vertices in the same scheduling cluster.
 *
 * For each vertex in the graph, counts how many of its input edges come from vertices
 * that belong to the same scheduling cluster (as determined by connected component
 * analysis on scheduling edges). This information is used to relax dependency requirements
 * for jobs within the same atomic/synchronous scheduling group.
 *
 * @param g Layer job graph
 * @param clusters Vector mapping vertex IDs to cluster IDs (-1 for unclustered vertices)
 * @return Map from vertex ID to count of same-cluster inputs
 *
 * @par Purpose
 * Jobs in the same scheduling cluster may have relaxed dependency requirements since
 * they are scheduled together as a group. This count helps determine when a job is
 * truly schedulable by excluding intra-cluster dependencies from the check.
 *
 * @par Example
 * @code{.cpp}
 * std::vector<int> clusters = {0, 0, 1, 1, -1};  // Two clusters + one unclustered
 * auto counts = count_same_cluster_inputs(graph, clusters);
 * // Vertex 1 in cluster 0 with input from vertex 0 (also cluster 0) has count = 1
 * @endcode
 *
 * @see SchedulingEdgesScheduler::schedule_impl()
 * @see SchedulingEdgesScheduler::check_scheduling_edges()
 */
std::unordered_map<LayerJobGraph::VertexDescriptor, int> count_same_cluster_inputs(const BaseLayerJobGraphType& g,
                                                                                   const std::vector<int>& clusters) {
  using Vertex = LayerJobGraph::VertexDescriptor;
  using Edge = LayerJobGraph::EdgeDescriptor;
  std::unordered_map<Vertex, int> same_cluster_inputs;
  for (Vertex v : b::make_iterator_range(b::vertices(g))) {
    same_cluster_inputs[v] = 0;
    if (clusters[v] == -1)
      continue;
    for (Edge e : b::make_iterator_range(b::in_edges(v, g))) {
      Vertex source = b::source(e, g);
      if (clusters[source] == clusters[v])
        same_cluster_inputs[v]++;
    }
  }
  return same_cluster_inputs;
}

bool SchedulingEdgesScheduler::share_common_resources(schedulable_job s_job1, schedulable_job s_job2) {
  Vertex v1 = s_job1.vertex_id;
  Vertex v2 = s_job2.vertex_id;
  const auto& job1 = job_cache_[v1];
  const auto& job2 = job_cache_[v2];

  if (job1 && job2) {  // if two jobs
    const auto& t_job1 = transfer_cache_[v1];
    const auto& t_job2 = transfer_cache_[v2];
    if (t_job1 && t_job2) {  // if two transfers
      // bool same_sources = t_job1->interconnectResources()[0]->src() == t_job2->interconnectResources()[0]->src();
      // bool same_targets = t_job1->interconnectResources()[0]->trg() == t_job2->interconnectResources()[0]->trg();
      // return same_sources && same_targets;
      return true;
    }
    if (!t_job1 && !t_job2) {
      auto resource1 = std::dynamic_pointer_cast<ResourceNode>(job1->resource()->parent());
      auto resource2 = std::dynamic_pointer_cast<ResourceNode>(job2->resource()->parent());
      return resource1->getResourcePath() == resource2->getResourcePath();
    } else {  // lets have a safe assumption (a transfer and a compute job)
      return true;
    }
  } else {  // one of them is virtual
    return false;
  }
}

bool SchedulingEdgesScheduler::check_scheduling_edges(Vertex vertex_id) {
  for (auto e : b::make_iterator_range(b::out_edges(vertex_id, graph_))) {
    if (std::static_pointer_cast<Dependency>(graph_[e])->schedulingDependencyType() != SchedulingDependencyType::UNSPECIFIED) {
      Vertex target = b::target(e, graph_);
      if (!check_scheduling_edges(target))
        return false;
    }
  }
  if (upstream_jobs_.contains(vertex_id) && job_cache_[vertex_id] && !transfer_cache_[vertex_id]) {
    uint64_t free_channels = free_channels_.at(job_cache_[vertex_id]->resource()->parent());
    if (free_channels == 0)
      return false;
  }
  int in_degree = b::in_degree(vertex_id, graph_);
  return n_inputs_scheduled_[vertex_id] >= in_degree - same_cluster_inputs_[vertex_id];
}

bool SchedulingEdgesScheduler::is_job_schedulable(Vertex vertex_id) {
  if (b::in_degree(vertex_id, graph_) != n_inputs_scheduled_[vertex_id])
    return false;
  if (upstream_jobs_.contains(vertex_id) && job_cache_[vertex_id] && !transfer_cache_[vertex_id]) {
    uint64_t free_channels = free_channels_.at(job_cache_[vertex_id]->resource()->parent());
    if (free_channels == 0)
      return false;
  }
  return check_scheduling_edges(vertex_id);
}

latency_t SchedulingEdgesScheduler::calculate_transfer_earliest_start_time(std::shared_ptr<TransferJob> transfer_job,
                                                                           latency_t earliest_start_time) {
  for (const auto& interconnect : transfer_job->interconnectResources()) {
    const auto& intervals = interconnect->occupancyIntervals();
    if (!intervals.empty())
      earliest_start_time = std::max(earliest_start_time, intervals.rbegin()->end());
  }
  return earliest_start_time;
}

latency_t SchedulingEdgesScheduler::calculate_job_earliest_start_time(std::shared_ptr<Job> job, latency_t earliest_start_time) {
  auto parent_resource = std::dynamic_pointer_cast<ResourceNode>(job->resource()->parent());
  const auto& occupancy_intervals = parent_resource->occupancyIntervals();
  if (!occupancy_intervals.empty())
    earliest_start_time = std::max(earliest_start_time, occupancy_intervals.rbegin()->end());
  return earliest_start_time;
}

latency_t SchedulingEdgesScheduler::calculate_earliest_start_time(Vertex vertex_id, latency_t earliest_start_time) {
  JobLatencies latencies;
  if (const auto& transfer_job = transfer_cache_[vertex_id]) {
    earliest_start_time = calculate_transfer_earliest_start_time(transfer_job, earliest_start_time);
    latencies = transfer_job->getLatency();
  } else if (const auto& job = job_cache_[vertex_id]) {
    earliest_start_time = calculate_job_earliest_start_time(job, earliest_start_time);
    latencies = job->getLatency();
  } else {
    latencies = JobLatencies(0, 0, 0);
  }
  latency_t latest_downstream_earliest_start_time = -1;
  for (auto e : b::make_iterator_range(b::out_edges(vertex_id, graph_))) {
    const auto edge = std::static_pointer_cast<Dependency>(graph_[e]);
    Vertex downstream_target = b::target(e, graph_);
    latency_t downstream_earliest_start_time = earliest_start_time_[downstream_target];
    if (edge->schedulingDependencyType() == SchedulingDependencyType::ATOMIC) {
      downstream_earliest_start_time = std::max(downstream_earliest_start_time, earliest_start_time + latencies.next_job_offset);
      downstream_earliest_start_time = calculate_earliest_start_time(downstream_target, downstream_earliest_start_time);
      earliest_start_time = std::max(earliest_start_time, downstream_earliest_start_time - latencies.next_job_offset);
    } else if (edge->schedulingDependencyType() == SchedulingDependencyType::SYNCHRONOUS) {
      downstream_earliest_start_time = std::max(downstream_earliest_start_time, earliest_start_time);
      downstream_earliest_start_time = calculate_earliest_start_time(downstream_target, downstream_earliest_start_time);
      earliest_start_time = std::max(earliest_start_time, downstream_earliest_start_time);
    }
  }
  return earliest_start_time;
}

void SchedulingEdgesScheduler::update_source_resource_channels(Vertex vertex_id) {
  for (Vertex upstream_job : upstream_jobs_.at(vertex_id)) {
    if (transfer_cache_[upstream_job])
      continue;
    bool can_release = true;
    for (Vertex downstream_job : downstream_jobs_.at(upstream_job)) {
      if (downstream_job != vertex_id && is_scheduled_[downstream_job] == false) {
        can_release = false;
        break;
      }
    }
    if (can_release) {
      const auto& releasing_job = job_cache_[vertex_id];
      const auto& released_job = job_cache_[upstream_job];
      auto resource = std::dynamic_pointer_cast<ResourceNode>(released_job->resource()->parent());
      // Use released_job->endTime() rather than rbegin()->end(): with high batch sizes the same
      // resource (e.g. mvm_cluster) runs later-batch/layer jobs whose occupancy intervals appear
      // after this specific upstream job, making rbegin()->end() > releasing_job->startTime().
      // The invariant and stall accounting must be anchored to the specific job being released.
      assert(released_job->endTime() <= releasing_job->startTime());
      if (free_channels_.at(resource) == 0) {
        if (released_job->endTime() != releasing_job->startTime()) {
          spdlog::trace("Job {} stalled resource {} by {} cycles", releasing_job->id(), resource->getResourceName(),
                        releasing_job->startTime() - released_job->endTime());
          resource->occupancyIntervals().insert({released_job->endTime(), releasing_job->startTime()});
        }
      }
      free_channels_.at(resource) = std::min(free_channels_.at(resource) + 1, resource->channels());

      if (free_channels_[resource] > resource->channels())
        throw errors::OutOfRange(std::format("Job {}@ resource {}: Resource number of free channels {} exceeds {}", vertex_id,
                                             resource->name(), free_channels_[resource], resource->channels()));
    }
  }
}

std::vector<schedulable_job> SchedulingEdgesScheduler::schedule_job(Vertex vertex_id) {
  latency_t earliest_start_time;
  JobLatencies latencies;
  if (job_cache_[vertex_id] == nullptr) {  // Is a virtual node
    spdlog::trace("Non Job Vertex {} scheduled at time {} ...", vertex_id, earliest_start_time_[vertex_id]);
    earliest_start_time = earliest_start_time_[vertex_id];
  } else {  // Is a transfer or regular job
    earliest_start_time = calculate_earliest_start_time(vertex_id, earliest_start_time_[vertex_id]);
    if (const auto& job = transfer_cache_[vertex_id]) {  // it is a transfer job
      int num_transfers = 1;  // job->width() / job->interconnectBandwidth() + ((job->width() % job->interconnectBandwidth() != 0) ? 1 : 0);
      latencies = job->getLatency();
      latency_t total_transfer_latency = num_transfers * latencies.true_job_latency;
      latency_t total_next_job_offset = num_transfers * latencies.next_job_offset;
      for (auto& interconnect : job->interconnectResources()) {
        interconnect->occupancyIntervals().insert(
            {earliest_start_time, earliest_start_time + total_transfer_latency - latencies.pipeline_stages});  // mark as occupied
        // we also need to mark the reverse direction if the interconnect type is bi
        if (interconnect->interconnectEdgeType() == InterconnectEdgeType::BI) {
          interconnect->reverse()->occupancyIntervals().insert(
              {earliest_start_time, earliest_start_time + total_transfer_latency - latencies.pipeline_stages});
        }
      }
      job->time(Interval(earliest_start_time, earliest_start_time + total_transfer_latency));
      spdlog::trace("Job {} scheduled with TransferJob from {} to {}", vertex_id, earliest_start_time,
                    earliest_start_time + total_transfer_latency);
      earliest_start_time_[vertex_id] = job->startTime();
    } else if (const auto& job = job_cache_[vertex_id]) {  // it is a compute job
      auto parent_resource = std::dynamic_pointer_cast<ResourceNode>(job->resource()->parent());
      latencies = job->getLatency();
      parent_resource->occupancyIntervals().insert({earliest_start_time, earliest_start_time + latencies.true_job_latency -
                                                                             latencies.pipeline_stages});  // mark resource as occupied
      job->time(Interval(earliest_start_time, earliest_start_time + latencies.true_job_latency));
      spdlog::trace("Job {} scheduled with StatefulResource from {} to {}", vertex_id, earliest_start_time,
                    earliest_start_time + latencies.true_job_latency);
      earliest_start_time_[vertex_id] = job->startTime();
      if (upstream_jobs_.contains(vertex_id)) {
        free_channels_.at(parent_resource)--;
        if (free_channels_[parent_resource] == UINT64_MAX)
          throw errors::OutOfRange(std::format("Job {}@ resource {}: free channels < 0", vertex_id, job->resource()->name()));
      }
    } else {
      throw errors::Runtime("Job is neither a transfer job nor a compute job.");
    }
    if (upstream_jobs_.contains(vertex_id))
      update_source_resource_channels(vertex_id);
  }
  std::vector<schedulable_job> new_jobs =
      new_candidate_jobs(vertex_id, earliest_start_time, earliest_start_time + latencies.next_job_offset);
  std::vector<schedulable_job> return_jobs;
  for (auto& new_job : new_jobs) {
    if (auto [e, exists] = b::edge(vertex_id, new_job.vertex_id, graph_); exists) {
      if (std::static_pointer_cast<Dependency>(graph_[e])->schedulingDependencyType() != SchedulingDependencyType::UNSPECIFIED) {
        auto downstream_jobs = schedule_job(new_job.vertex_id);
        return_jobs.insert(return_jobs.end(), downstream_jobs.begin(), downstream_jobs.end());
      } else {
        return_jobs.push_back(new_job);
      }
    }
  }
  return return_jobs;
}

latency_t SchedulingEdgesScheduler::schedule_impl() {
  using UndirectedGraphType = ghl::UndirectedGraph<VertexType, EdgeType>;
  using FG = b::filtered_graph<UndirectedGraphType, DependencyEdgeFilter, DependencyVertexFilter>;

  /** We have to build a few utility structures for efficiently running the scheduler without recomputing
   * many values at every schedule_job call. Specifically, we need:
   * - upstream_jobs_: A map of reachable upstream jobs from every job. These are jobs supplying data to the
   * current job, and are needed to release the upstream job hardware resource when the downstream job runs.
   * - downstream_jobs_: A map of reachable downstream jobs from every job. When a downstream job runs and
   * finds the upstream job, before releasing the upstream resource, it needs to be checked that the upstream
   * job's downstream jobs have all run.
   * - same_cluster_inputs_: A map of the number of inputs for each vertex that comes from within the same
   * "cluster" of nodes that are connected by ATOMIC or SYNCHRONOUS edges. This is needed because such clusters
   * must schedule all of their jobs in one shot, so every job must be checked for readiness. A job is "ready"
   * when all of its input edges are complete, but since downstream jobs are by definition not ready, the actual
   * check is number of input edges minus number of input edges coming from within the same cluster. Building up
   * this list is a bit complicated, using multiple boost graph features, but basically we need to filter the graph
   * into discrete lists of vertices, where each list corresponds to a cluster of nodes that are connected with
   * ATOMIC or SYNCHRONOUS edges.
   */
  // Create an undirected graph to filter the original graph in all directions
  UndirectedGraphType u_graph;
  b::copy_graph(graph_, u_graph);
  /** Filter the graph by DependencyVertexFilter and DependencyEdgeFilter. These filters only keep nodes connected
   * by non-UNSPECIFIED edges, meaning that the resulting graph will have many disconnected subgraphs, where the nodes
   * of each subgraph are connected by non-UNSPECIFIED edges.
   */
  FG gf(u_graph, DependencyEdgeFilter{u_graph}, DependencyVertexFilter{u_graph});
  /**
   * Now, create a vector clusters of integers, one for each vertex. Run this vector through boost::connected_components.
   * The result will be that groups of vertices reachable from each other will receive the same index value in clusters.
   * E.g., if the filtered graph is A->B C D->E, the contents of clusters after connected_components will be [0,0,1,2,2].
   * Note that the above graph filter above is applied lazily rather than creating a graph copy. What this means is that
   * b::num_vertices(gf) returns the number of vertices in the original graph, not filtered vertices. When connected
   * components iterates over the vertices of gf, filtered vertices are skipped, leaving their value as -1.
   */
  std::vector<int> clusters(b::num_vertices(gf), -1);
  b::connected_components(gf, &clusters[0]);
  /** Now, for each vertex, if it belongs to a cluster, count the number of inputs belonging to the same cluster and
   * store the number to same_cluster_inputs_. This number will be subtracted from total input when calculating
   * vertex readiness when it is checked as a downstream job.
   */
  same_cluster_inputs_ = count_same_cluster_inputs(graph_, clusters);
  for (auto vertex : b::make_iterator_range(b::vertices(graph_))) {
    if (job_cache_[vertex]) {
      auto [downstream_jobs, upstream_jobs] = find_downstream_upstream_jobs(graph_, vertex);
      if (!downstream_jobs.empty())
        downstream_jobs_.emplace(vertex, std::move(downstream_jobs));
      upstream_jobs_.emplace(vertex, std::move(upstream_jobs));
      if (!transfer_cache_[vertex]) {
        auto resource = std::dynamic_pointer_cast<ResourceNode>(job_cache_[vertex]->resource()->parent());
        free_channels_.emplace(resource, resource->channels());
      }
    }
  }
  // upstream jobs keep all the upstream jobs but we do not want to keep the jobs within the same resource.
  filter_upstream_jobs();
  spdlog::debug("Scheduling...");
  latency_t max_end_time = 0;
  std::vector<schedulable_job> unschedulable_jobs;

  while (!schedulable_candidate_jobs_.empty()) {
    bool scheduled_any_job = false;
    while (!schedulable_candidate_jobs_.empty()) {
      schedulable_job candidate_job = schedulable_candidate_jobs_.top();
      Vertex v = candidate_job.vertex_id;
      schedulable_candidate_jobs_.pop();
      if (is_job_schedulable(v)) {
        scheduled_any_job = true;
        auto new_candidate_jobs = schedule_job(v);
        for (const auto& new_candidate_job : new_candidate_jobs)
          schedulable_candidate_jobs_.push(new_candidate_job);
        for (const auto& candidate_job : unschedulable_jobs)
          schedulable_candidate_jobs_.push(candidate_job);
        unschedulable_jobs.clear();
        if (job_cache_[v]) {
          JobQueue new_schedulable_candidate_jobs;
          while (!schedulable_candidate_jobs_.empty()) {
            schedulable_job old_candidate_job = schedulable_candidate_jobs_.top();
            schedulable_candidate_jobs_.pop();
            old_candidate_job.earliest_start_time =
                calculate_earliest_start_time(old_candidate_job.vertex_id, old_candidate_job.earliest_start_time);
            earliest_start_time_[old_candidate_job.vertex_id] = old_candidate_job.earliest_start_time;
            new_schedulable_candidate_jobs.push(old_candidate_job);
          }
          while (!new_schedulable_candidate_jobs.empty()) {
            schedulable_candidate_jobs_.push(new_schedulable_candidate_jobs.top());
            new_schedulable_candidate_jobs.pop();
          }
        }
        is_scheduled_[v] = true;
        if (const auto& job = job_cache_[v]) {
          max_end_time = std::max(job->endTime(), max_end_time);
        }
      } else
        unschedulable_jobs.push_back(candidate_job);
    }
    // Retrying the same candidates without any scheduling in between can never succeed, so this is a deadlock.
    if (!scheduled_any_job) {
      // Find the job of the scheduling edge chain that prevents the candidate from being scheduled
      std::function<std::optional<Vertex>(Vertex)> find_blocking_job = [&](Vertex v) -> std::optional<Vertex> {
        for (auto e : b::make_iterator_range(b::out_edges(v, graph_)))
          if (std::static_pointer_cast<Dependency>(graph_[e])->schedulingDependencyType() != SchedulingDependencyType::UNSPECIFIED)
            if (auto blocking_job = find_blocking_job(b::target(e, graph_)))
              return blocking_job;
        bool has_no_free_channel = upstream_jobs_.contains(v) && job_cache_[v] && !transfer_cache_[v] &&
                                   free_channels_.at(job_cache_[v]->resource()->parent()) == 0;
        if (has_no_free_channel || n_inputs_scheduled_[v] < b::in_degree(v, graph_) - same_cluster_inputs_[v])
          return v;
        return std::nullopt;
      };
      std::string blocked_jobs;
      for (const auto& candidate_job : unschedulable_jobs) {
        Vertex v = candidate_job.vertex_id;
        blocked_jobs += std::format("\n  vertex {} ({})", v, std::dynamic_pointer_cast<VirtualNode>(graph_[v])->opName());
        if (auto blocking_job = find_blocking_job(v)) {
          Vertex b_v = *blocking_job;
          blocked_jobs += std::format(" waits for vertex {} ({}): {} of {} inputs scheduled", b_v,
                                      std::dynamic_pointer_cast<VirtualNode>(graph_[b_v])->opName(), n_inputs_scheduled_[b_v],
                                      b::in_degree(b_v, graph_));
          if (job_cache_[b_v] && !transfer_cache_[b_v] && upstream_jobs_.contains(b_v)) {
            auto resource = std::dynamic_pointer_cast<ResourceNode>(job_cache_[b_v]->resource()->parent());
            blocked_jobs += std::format(", resource {} has {} of {} channels free", resource->getResourceName(),
                                        free_channels_.at(resource), resource->channels());
            // Name the scheduled jobs holding the channels of the resource and the downstream jobs they wait for
            for (const auto& [holder, downstream] : downstream_jobs_) {
              if (!is_scheduled_[holder] || transfer_cache_[holder] || !upstream_jobs_.contains(holder) ||
                  job_cache_[holder]->resource()->parent() != resource)
                continue;
              auto unscheduled = std::ranges::find_if(downstream, [this](Vertex d) { return !is_scheduled_[d]; });
              if (unscheduled != downstream.end())
                blocked_jobs += std::format("\n      held by vertex {} ({}) until vertex {} ({}) is scheduled", holder,
                                            std::dynamic_pointer_cast<VirtualNode>(graph_[holder])->opName(), *unscheduled,
                                            std::dynamic_pointer_cast<VirtualNode>(graph_[*unscheduled])->opName());
            }
          }
        }
      }
      throw errors::Runtime(std::format("Scheduling deadlock: none of the {} remaining candidate jobs can be scheduled:{}",
                                        unschedulable_jobs.size(), blocked_jobs));
    }
    for (const auto& candidate_job : unschedulable_jobs) {
      // candidate_job.earliest_start_time = calculate_earliest_start_time(candidate_job.vertex_id, candidate_job.earliest_start_time);
      schedulable_candidate_jobs_.push(candidate_job);
    }
    unschedulable_jobs.clear();
  }
  spdlog::debug("Finished scheduling all jobs.");
  return max_end_time;
}