/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file BareBonesScheduler.h
 * @brief Priority queue-based scheduler for layer job graphs with earliest-start-time ordering.
 *
 * This file defines the BareBonesScheduler class, which implements a simple
 * scheduling algorithm for TRACE layer job graphs. The scheduler assigns execution times
 * to jobs based on their dependencies and resource latencies, using a priority queue to
 * process jobs in earliest-start-time order.
 *
 * Key features:
 * - **Priority-based scheduling**: Jobs scheduled in order of earliest possible start time
 * - **Dependency tracking**: Ensures jobs execute only after all inputs are available
 * - **Pipelined execution**: Accounts for operation pipelining in latency calculations
 * - **Synchronous dependencies**: Special handling for operations requiring strict ordering
 * - **Multi-tenant support**: Can schedule subsets of merged graphs independently
 *
 * @par Limitations
 * This algorithm does not respect resource constraints. In other words, it will gladly
 * schedule many jobs using the same hardware resource simultaneously. It is meant as
 * a pipecleaner scheduler to make sure the model is properly structured.
 *
 * @par Scheduling Algorithm
 * 1. Initialize root jobs (those with no dependencies) in the priority queue
 * 2. While queue is not empty:
 *    - Pop job with earliest start time
 *    - If all dependencies satisfied, schedule it:
 *      - Compute latency from resource and tensor sizes
 *      - Assign start and end times
 *      - Add successor jobs to queue if their dependencies are satisfied
 *    - If dependencies not satisfied, re-queue the job
 * 3. Return maximum end time across all jobs
 *
 * @see BaseScheduler
 * @see schedulable_job
 * @see Job
 */

#ifndef RUNTIME_BAREBONESSCHEDULER
#define RUNTIME_BAREBONESSCHEDULER

#include <queue>
#include <unordered_map>
#include "../jobs/job.h"
#include "BaseScheduler.h"

/**
 * @struct cmpStartTime
 * @brief Comparator for priority queue ordering by earliest start time.
 *
 * This comparator implements a min-heap ordering for the job priority queue,
 * ensuring jobs with earlier start times are processed first. When start times
 * are equal, it uses vertex ID as a tiebreaker (though this is noted as a heuristic).
 *
 * @par Ordering Rules
 * 1. Primary: Earlier start time has higher priority (min-heap)
 * 2. Secondary: Lower vertex ID has higher priority (tiebreaker)
 * 3. Error: Throws if two jobs have identical vertex IDs (should never happen)
 *
 * @note The vertex ID tiebreaker is acknowledged as a heuristic and may be
 *       improved in future versions.
 */
struct cmpStartTime {
  /**
   * @brief Comparison operator for priority queue ordering.
   *
   * Returns true if job 'a' should be processed after job 'b' (lower priority).
   * This creates a min-heap where jobs with earlier start times are processed first.
   *
   * @param a First schedulable job to compare
   * @param b Second schedulable job to compare
   * @return true if 'a' has lower priority than 'b' (should be processed later)
   *
   * @throws errors::Runtime If both jobs have the same vertex ID (invalid state)
   */
  bool operator()(const schedulable_job& a, const schedulable_job& b) {
    if (a.earliest_start_time != b.earliest_start_time)
      return a.earliest_start_time > b.earliest_start_time;
    else if (a.vertex_id != b.vertex_id)  // TODO: make this less hacky. ID is a heuristic at best
      return a.vertex_id > b.vertex_id;
    else
      throw errors::Runtime(std::format("Matching vertex ids {} during schedling", a.vertex_id));
  }
};

/// Priority queue type for schedulable jobs, ordered by earliest start time
using JobQueue = std::priority_queue<schedulable_job, std::vector<schedulable_job>, cmpStartTime>;

/**
 * @class BareBonesScheduler
 * @brief Simple priority queue-based scheduler for layer job graphs.
 *
 * BareBonesScheduler implements a straightforward scheduling algorithm that assigns
 * execution times to jobs based on their dependencies and resource latencies. It uses
 * a priority queue to process jobs in order of their earliest possible start time,
 * ensuring dependencies are satisfied before scheduling.
 *
 * @par Example Usage
 * @code{.cpp}
 * // Create scheduler with graph
 * BareBonesScheduler scheduler(layer_job_graph.get_base_graph());
 *
 * // Schedule all jobs
 * latency_t total_latency = scheduler.schedule();
 * std::cout << "Total execution time: " << total_latency << " cycles\n";
 *
 * // Access scheduled times
 * for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
 *     auto job = std::dynamic_pointer_cast<Job>(graph[v]);
 *     if (job) {
 *         std::cout << "Job " << job->id() << ": "
 *                   << job->startTime() << " - " << job->endTime() << "\n";
 *     }
 * }
 * @endcode
 *
 * @see BaseScheduler
 * @see schedulable_job
 * @see Job
 * @see TransferJob
 */
class BareBonesScheduler : public BaseScheduler {
  using BaseScheduler::BaseScheduler;

 protected:
  /// Per-vertex flag tracking whether a vertex has been scheduled (indexed by vertex id)
  std::vector<bool> is_scheduled_;

  /// Per-vertex count of how many input dependencies have been scheduled (indexed by vertex id)
  std::vector<int> n_inputs_scheduled_;

  /// Per-vertex earliest possible start time (indexed by vertex id)
  std::vector<latency_t> earliest_start_time_;

  /// Per-vertex end time (indexed by vertex id; currently unused in scheduling logic)
  std::vector<latency_t> end_time_;

  /// Per-vertex Job cache — populated once in init_root_candidates(), null for non-Job vertices
  std::vector<std::shared_ptr<Job>> job_cache_;

  /// Per-vertex TransferJob cache — populated once in init_root_candidates(), null for non-TransferJob vertices
  std::vector<std::shared_ptr<TransferJob>> transfer_cache_;

  /// Priority queue of jobs ready to be scheduled, ordered by earliest start time
  JobQueue schedulable_candidate_jobs_ = {};

  /**
   * @brief Core scheduling implementation called by public schedule methods.
   *
   * Implements the main scheduling loop that processes jobs from the priority queue
   * until all jobs are scheduled. Assumes root candidates have already been initialized.
   *
   * @return Maximum end time across all scheduled jobs (total execution latency)
   */
  latency_t schedule_impl() override;

 public:
  /**
   * @brief Initializes root candidate jobs for scheduling.
   *
   * Identifies all vertices with no input dependencies (in-degree = 0) and adds them
   * to the priority queue with start time 0. Also initializes scheduling state maps
   * for all vertices in the graph.
   *
   * @post schedulable_candidate_jobs_ contains all root vertices
   * @post All state maps (is_scheduled_, n_inputs_scheduled_, etc.) are initialized
   */
  void init_root_candidates();

  /**
   * @brief Creates new candidate jobs after scheduling a vertex.
   *
   * After a vertex is scheduled, this method:
   * 1. Marks the vertex as scheduled
   * 2. Computes earliest start times for successor vertices based on:
   *    - Pipelined end time (default)
   *    - Synchronous start time (for SYNCHRONOUS dependencies)
   *    - True end time (for operations requiring staging)
   * 3. Increments input counters for successors
   * 4. Returns successors that are now ready to schedule
   *
   * @param vertex_id Vertex that was just scheduled
   * @param start_time Scheduled start time of the vertex
   * @param end_time Pipelined end time of the vertex (when next job can start)
   * @return Vector of new schedulable jobs (successors with all inputs satisfied)
   *
   * @par Synchronous Dependencies
   * If an edge has SchedulingDependencyType::SYNCHRONOUS, the successor must start
   * at the same time as the current job (parallel execution).
   *
   * @par Staging Requirements
   * If a successor job's resource requires staging (Op::staging() == true), it must
   * wait for the complete output (true end time) rather than pipelined end time.
   */
  std::vector<schedulable_job> new_candidate_jobs(Vertex vertex_id, latency_t start_time, latency_t end_time);

  /**
   * @brief Checks if a job is ready to be scheduled.
   *
   * A job is schedulable when all its input dependencies have been scheduled.
   * This is determined by comparing the vertex's in-degree with the count of
   * scheduled inputs.
   *
   * @param vertex_id Vertex to check for schedulability
   * @return true if all input dependencies are satisfied, false otherwise
   */
  bool is_job_schedulable(Vertex vertex_id) override;

  /**
   * @brief Schedules a single job and returns new candidate jobs.
   *
   * Performs the core scheduling operation for one vertex:
   * 1. Retrieves the Job object (or handles non-Job vertices)
   * 2. Computes latency based on job type:
   *    - **Regular Job**: Latency from Op resource via getLatency()
   *    - **Transfer Job**: Latency based on transfer width and interconnect bandwidth
   *    - **Non-Job vertex**: Zero latency (e.g., I/O layers)
   * 3. Assigns start and end times to the job
   * 4. Returns new candidate jobs (successors ready to schedule)
   *
   * @param vertex_id Vertex to schedule
   * @return Vector of new schedulable jobs created by scheduling this vertex
   *
   * @par Transfer Job Scheduling
   * For TransferJob vertices:
   * - Computes number of transfers: `ceil(transfer_width / interconnect_bandwidth)`
   * - Total latency: `num_transfers * transfer_latency`
   * - Accounts for bandwidth bottlenecks in the transfer path
   *
   * @par Pipelined Operations
   * Jobs with pipeline stages allow the next job to start before full completion:
   * - Start time for next job: `start_time + next_job_offset`
   * - Actual end time: `start_time + true_job_latency`
   */
  std::vector<schedulable_job> schedule_job(Vertex vertex_id) override;

  /**
   * @brief Schedules all jobs in the graph.
   *
   * Public interface for full graph scheduling. Initializes root candidates
   * and delegates to schedule_impl() for the main scheduling loop.
   *
   * @return Maximum end time across all jobs (total execution latency in cycles)
   *
   * @post All Job vertices have assigned start and end times
   * @post is_scheduled_ map reflects all scheduled vertices
   *
   * @par Example
   * @code{.cpp}
   * BareBonesScheduler scheduler(graph);
   * latency_t total_time = scheduler.schedule();
   * std::cout << "Execution completes in " << total_time << " cycles\n";
   * @endcode
   */
  latency_t schedule() override;

  /**
   * @brief Schedules only jobs matching the specified model prefix (multi-tenant scheduling).
   *
   * Enables selective scheduling of merged graphs where multiple models coexist.
   * Only vertices whose mapping names start with the given prefix are scheduled.
   * This is used when multiple models are merged via LayerJobGraph::merge().
   *
   * @param model_prefix Set of subgraph prefixes to schedule (e.g., {"0", "1"})
   * @return Maximum end time across scheduled jobs in the restricted subset
   *
   * @post Only jobs with matching prefixes have assigned start/end times
   * @post Other jobs retain their previous timing state (typically -1 for unscheduled)
   *
   * @par Example
   * @code{.cpp}
   * // After merging two models with prefixes "0" and "1"
   * std::unordered_set<std::string> prefixes = {"0"};
   * latency_t model0_time = scheduler.schedule_restricted(prefixes);
   * // Only model 0 is scheduled; model 1 remains unscheduled
   * @endcode
   *
   * @see LayerJobGraph::merge()
   * @see LayerJobGraph::execute_restricted()
   */
  latency_t schedule_restricted(std::unordered_set<std::string> const& model_prefix);

  /**
   * @brief Resets scheduling state for all vertices in the graph.
   *
   * Clears all scheduling-related state from vertices, preparing the graph for
   * re-scheduling with different parameters or configurations. This includes:
   * - Resolved symbolic dimensions
   * - Start and end times
   * - Cached scheduling metadata
   *
   * @post All vertices have start_time = -1 and end_time = -1
   * @post Symbolic dimensions are cleared (but symbolic expressions remain)
   *
   * @note This method delegates to VirtualNode::reset_scheduling_state() for each vertex
   */
  void reset_scheduling_states() override;
};

#endif
