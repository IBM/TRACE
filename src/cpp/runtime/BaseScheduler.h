/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file BaseScheduler.h
 * @brief Abstract base class for layer job graph schedulers.
 *
 * This file defines the BaseScheduler interface that all scheduler implementations
 * must inherit from. Schedulers are responsible for assigning execution times to
 * jobs in the layer job graph while respecting dependencies and resource constraints.
 *
 * Key responsibilities:
 * - Determine execution order of jobs based on dependencies
 * - Assign start and end times to each job
 * - Track which jobs are ready to be scheduled
 * - Support re-scheduling by resetting state
 *
 * @see BareBonesScheduler
 * @see ConflictAwareScheduler
 * @see ListScheduler
 */

#ifndef RUNTIME_BASESCHEDULER
#define RUNTIME_BASESCHEDULER

#include "../layer_job_graph/layer_job_graph.h"
#include "../utils/interval.h"

/**
 * @brief Represents a job that is ready to be scheduled in the execution timeline.
 *
 * This structure encapsulates the scheduling metadata for a job vertex in the layer job graph.
 * It is used by scheduler implementations to track jobs that have all their dependencies satisfied
 * and are candidates for scheduling. The struct is typically created when a job becomes schedulable
 * (i.e., all its input dependencies have been scheduled) and is used to determine when and how
 * the job should be placed in the execution timeline.
 *
 * @see BaseScheduler::schedule_job()
 */
struct schedulable_job {
  /**
   * @brief The vertex descriptor identifying this job in the layer job graph.
   *
   * This ID uniquely identifies the job vertex within the LayerJobGraph and is used
   * to access the job's properties and relationships in the graph structure.
   */
  LayerJobGraph::VertexDescriptor vertex_id;

  /**
   * @brief The earliest time at which this job can begin execution.
   *
   * This value represents the minimum start time for the job, determined by the completion
   * times of all predecessor jobs. A value of -1 indicates that the earliest start time has not
   * yet been calculated. The actual scheduled start time may be later than this value due
   * to resource conflicts or other scheduling constraints.
   */
  latency_t earliest_start_time = -1;

  /**
   * @brief Flag indicating whether scheduling of this job has failed.
   *
   * When true, indicates that the scheduler was unable to successfully schedule this job,
   * typically due to resource conflicts or constraint violations. This flag can be used by
   * advanced schedulers to track and potentially retry failed scheduling attempts.
   */
  bool failed_scheduling = false;
};

/**
 * @class BaseScheduler
 * @brief Abstract base class for scheduling jobs in a layer job graph.
 *
 * BaseScheduler provides the interface that all scheduler implementations must follow.
 * Schedulers assign execution times to jobs while respecting data dependencies and
 * optionally considering resource constraints. The base class holds a reference to
 * the graph being scheduled and defines the core scheduling operations.
 *
 * @par Scheduler Lifecycle
 * 1. Construct scheduler with a layer job graph
 * 2. Call schedule() to compute execution times for all jobs
 * 3. Access job start/end times from the graph vertices
 * 4. Optionally call reset_scheduling_states() to clear and re-schedule
 *
 * @par Implementing a Scheduler
 * Derived classes must implement:
 * - schedule_impl(): Core scheduling algorithm
 * - schedule(): Public interface for full graph scheduling
 * - is_job_schedulable(): Check if a job's dependencies are satisfied
 * - schedule_job(): Assign times to a single job and return new candidates
 * - reset_scheduling_states(): Clear all scheduling state from the graph
 *
 * @see BareBonesScheduler
 * @see ConflictAwareScheduler
 * @see ListScheduler
 */
class BaseScheduler {
  friend class BareBonesScheduler;
  friend class ConflictAwareScheduler;
  friend class ListScheduler;

 protected:
  /// The layer job graph being scheduled
  BaseLayerJobGraphType graph_;

  /**
   * @brief Core scheduling implementation to be defined by derived classes.
   *
   * This protected method contains the main scheduling algorithm logic. It is called
   * by the public schedule() method after any necessary initialization. Implementations
   * should process jobs in an appropriate order and assign start/end times to each.
   *
   * @return Maximum end time across all scheduled jobs (total execution latency)
   *
   * @note This method assumes any necessary initialization (e.g., root candidates)
   *       has already been performed by the calling method.
   */
  latency_t virtual schedule_impl() = 0;

 public:
  /// Vertex descriptor type for graph traversal
  using Vertex = LayerJobGraph::VertexDescriptor;

  /// Edge descriptor type for graph traversal
  using Edge = LayerJobGraph::EdgeDescriptor;

  /**
   * @brief Constructs a scheduler for the given layer job graph.
   *
   * @param graph The layer job graph to be scheduled (stored by reference)
   */
  explicit BaseScheduler(const BaseLayerJobGraphType& graph) : graph_(graph) {}

  /**
   * @brief Schedules all jobs in the graph and returns total execution time.
   *
   * This is the main public interface for scheduling. Implementations should:
   * 1. Initialize any necessary data structures
   * 2. Identify root jobs (those with no dependencies)
   * 3. Process jobs in dependency order
   * 4. Assign start and end times to each job
   * 5. Return the maximum end time
   *
   * @return Maximum end time across all jobs (total execution latency in cycles)
   *
   * @post All Job vertices in the graph have assigned start and end times
   *
   * @par Example
   * @code{.cpp}
   * auto scheduler = std::make_unique<BareBonesScheduler>(graph.get_base_graph());
   * latency_t total_time = scheduler->schedule();
   * std::cout << "Total execution time: " << total_time << " cycles\n";
   * @endcode
   */
  latency_t virtual schedule() = 0;

  /**
   * @brief Checks whether a job is ready to be scheduled.
   *
   * A job is schedulable at minimum when all its input dependencies have been
   * satisfied (i.e., all predecessor jobs have been scheduled). More complex
   * schedulers may include other requirements.
   *
   * @param vertex_id The vertex to check for schedulability
   * @return true if all dependencies are satisfied and the job can be scheduled
   * @return false if the job still has unscheduled dependencies
   *
   * @par Example
   * @code{.cpp}
   * if (scheduler->is_job_schedulable(vertex_id)) {
   *     auto new_jobs = scheduler->schedule_job(vertex_id);
   *     // Process newly schedulable jobs...
   * }
   * @endcode
   */
  bool virtual is_job_schedulable(Vertex vertex_id) = 0;

  /**
   * @brief Schedules a single job and returns newly schedulable successor jobs.
   *
   * This method performs the core scheduling operation for one vertex:
   * 1. Computes the job's latency based on its resource and tensor sizes
   * 2. Assigns start and end times to the job
   * 3. Updates dependency tracking for successor jobs
   * 4. Returns a list of successor jobs that are now ready to schedule
   *
   * @param vertex_id The vertex to schedule
   * @return Vector of schedulable_job structs representing successors that are
   *         now ready to be scheduled (all their dependencies satisfied)
   *
   * @pre The job must be schedulable (is_job_schedulable returns true)
   * @post The job has assigned start and end times
   * @post Successor jobs have updated dependency counts
   *
   * @par Example
   * @code{.cpp}
   * auto new_candidates = scheduler->schedule_job(vertex_id);
   * for (const auto& candidate : new_candidates) {
   *     priority_queue.push(candidate);
   * }
   * @endcode
   */
  std::vector<schedulable_job> virtual schedule_job(Vertex vertex_id) = 0;

  /**
   * @brief Resets all scheduling state in the graph for re-scheduling.
   *
   * Clears all scheduling-related metadata from vertices, preparing the graph
   * for a fresh scheduling pass. This includes:
   * - Start and end times (reset to -1)
   * - Resolved symbolic dimensions
   * - Resource occupancy intervals
   * - Any cached scheduling metadata
   *
   * @post All vertices have start_time = -1 and end_time = -1
   * @post Graph is ready for a new call to schedule()
   *
   * @par Use Cases
   * - Re-scheduling with different parameters
   * - Comparing multiple scheduling algorithms
   * - Iterative optimization of schedules
   *
   * @par Example
   * @code{.cpp}
   * scheduler->schedule();  // First schedule
   * // ... analyze results ...
   * scheduler->reset_scheduling_states();
   * scheduler->schedule();  // Re-schedule with different configuration
   * @endcode
   */
  virtual void reset_scheduling_states() = 0;

  /**
   * @brief Virtual destructor for proper cleanup of derived classes.
   */
  virtual ~BaseScheduler() = default;
};

#endif