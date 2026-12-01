/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file SchedulingEdgesScheduler.h
 * @brief Advanced scheduler supporting atomic and synchronous scheduling dependencies with channel management.
 *
 * This file defines the SchedulingEdgesScheduler class, which extends ConflictAwareScheduler
 * to handle explicit scheduling dependencies (ATOMIC and SYNCHRONOUS edges) and multi-channel
 * resource management. This scheduler is designed for complex scenarios where jobs must be
 * scheduled with strict ordering constraints and limited resource channels.
 *
 * Key features:
 * - **Atomic dependencies**: Jobs that must execute back-to-back without gaps
 * - **Synchronous dependencies**: Jobs that must start at the same time
 * - **Channel-based resource management**: Tracks available channels per resource
 * - **Upstream/downstream tracking**: Maintains job dependency relationships
 * - **Cluster-aware scheduling**: Groups jobs with scheduling edges into clusters
 * - **Stall detection**: Identifies and records resource stalls
 *
 * @par Scheduling Dependencies
 * - **ATOMIC**: Successor must start immediately after predecessor completes (no gap)
 * - **SYNCHRONOUS**: Successor must start at the same time as predecessor (parallel)
 * - **UNSPECIFIED**: Normal data dependency (successor waits for data availability)
 *
 * @par Channel Management
 * Resources can have multiple channels allowing concurrent job execution. The scheduler:
 * - Tracks free channels per resource
 * - Blocks scheduling when no channels are available
 * - Releases channels when all downstream jobs of an upstream job complete
 * - Records stall intervals when jobs wait for channel availability
 *
 * @see ConflictAwareScheduler
 * @see BaseScheduler
 * @see SchedulingDependencyType
 */

#ifndef RUNTIME_ATOMICEDGESCHEDULER
#define RUNTIME_ATOMICEDGESCHEDULER

#include <deque>
#include <unordered_map>
#include "../jobs/job.h"
#include "BareBonesScheduler.h"
#include "BaseScheduler.h"
#include "ConflictAwareScheduler.h"

/// Hash functor for shared_ptr keys — hashes the raw pointer address.
template <typename T>
struct SharedPtrHash {
  std::size_t operator()(const std::shared_ptr<T>& p) const noexcept { return std::hash<T*>{}(p.get()); }
};

/// Equality functor for shared_ptr keys — compares raw pointer addresses.
template <typename T>
struct SharedPtrEq {
  bool operator()(const std::shared_ptr<T>& a, const std::shared_ptr<T>& b) const noexcept { return a.get() == b.get(); }
};

/**
 * @class SchedulingEdgesScheduler
 * @brief Advanced scheduler with atomic/synchronous dependency support and channel management.
 *
 * SchedulingEdgesScheduler extends ConflictAwareScheduler to handle explicit scheduling
 * constraints beyond simple data dependencies. It manages multi-channel resources and
 * ensures that jobs with ATOMIC or SYNCHRONOUS edges are scheduled according to their
 * strict timing requirements.
 *
 * @par Scheduling Algorithm
 * 1. **Initialization**:
 *    - Identify scheduling edge clusters via connected components
 *    - Build upstream/downstream job maps for each vertex
 *    - Initialize channel counts for all resources
 *    - Filter upstream jobs to exclude same-resource dependencies
 *
 * 2. **Main Loop**:
 *    - Pop job from priority queue
 *    - Check if schedulable (dependencies + channel availability)
 *    - Calculate earliest start time considering:
 *      - Resource occupancy
 *      - Interconnect channel availability
 *      - ATOMIC/SYNCHRONOUS edge constraints
 *    - Schedule job and mark resources as occupied
 *    - Recursively schedule jobs connected by scheduling edges
 *    - Update channel availability when upstream jobs complete
 *    - Recalculate start times for jobs sharing resources
 *
 * 3. **Channel Management**:
 *    - Decrement free channels when scheduling a job with upstream dependencies
 *    - Increment free channels when all downstream jobs of an upstream job complete
 *    - Record stall intervals when jobs wait for channel availability
 *
 * @see ConflictAwareScheduler
 * @see BaseScheduler
 * @see SchedulingDependencyType
 * @see Dependency
 */
class SchedulingEdgesScheduler : public ConflictAwareScheduler {
  using ConflictAwareScheduler::ConflictAwareScheduler;

  /// Map tracking number of inputs from the same scheduling cluster for each vertex
  std::unordered_map<Vertex, int> same_cluster_inputs_;

  /// Map of downstream jobs (successors) for each vertex
  std::unordered_map<Vertex, std::vector<Vertex>> downstream_jobs_;

  /// Map of upstream jobs (predecessors) for each vertex
  std::unordered_map<Vertex, std::vector<Vertex>> upstream_jobs_;

  /// Map tracking number of free channels for each resource
  std::unordered_map<std::shared_ptr<ResourceNode>, uint64_t, SharedPtrHash<ResourceNode>, SharedPtrEq<ResourceNode>> free_channels_;

  /**
   * @brief Checks if a job is ready to be scheduled considering scheduling edges and channels.
   *
   * Extends ConflictAwareScheduler::is_job_schedulable() to additionally check:
   * 1. All regular dependencies are satisfied
   * 2. Resource has available channels (if job has upstream dependencies)
   * 3. All jobs connected by scheduling edges are also schedulable
   *
   * @param vertex_id Vertex to check for schedulability
   * @return true if job can be scheduled, false otherwise
   *
   * @see check_scheduling_edges()
   */
  bool is_job_schedulable(Vertex vertex_id) override;

  /**
   * @brief Schedules a single job with scheduling edge and channel management.
   *
   * Overrides ConflictAwareScheduler::schedule_job() to add:
   * 1. Calculation of earliest start time considering ATOMIC/SYNCHRONOUS edges
   * 2. Channel allocation/deallocation
   * 3. Recursive scheduling of jobs connected by scheduling edges
   * 4. Start time recalculation for jobs sharing resources
   *
   * @param vertex_id Vertex to schedule
   * @return Vector of new schedulable jobs (excluding those recursively scheduled)
   *
   * @par Scheduling Edge Handling
   * Jobs connected by ATOMIC or SYNCHRONOUS edges are scheduled recursively
   * within this method rather than being returned as candidates.
   *
   * @see calculate_earliest_start_time()
   * @see update_source_resource_channels()
   */
  std::vector<schedulable_job> schedule_job(Vertex vertex_id) override;

  /**
   * @brief Recursively checks if a job and its scheduling-edge successors are schedulable.
   *
   * Traverses the subgraph of jobs connected by scheduling edges (ATOMIC/SYNCHRONOUS)
   * and verifies that all can be scheduled. This ensures atomic groups are scheduled
   * together without interruption.
   *
   * @param vertex_id Vertex to check
   * @return true if vertex and all scheduling-edge successors are schedulable
   *
   * @par Recursion
   * For each outgoing scheduling edge, recursively checks the target vertex.
   * Also checks channel availability for jobs with upstream dependencies.
   */
  bool check_scheduling_edges(Vertex vertex_id);

  /**
   * @brief Calculates earliest start time considering scheduling edges and resource occupancy.
   *
   * Computes the earliest valid start time for a job by considering:
   * 1. Resource/interconnect occupancy (via helper methods)
   * 2. ATOMIC edge constraints (successor starts at predecessor_end)
   * 3. SYNCHRONOUS edge constraints (successor starts at predecessor_start)
   *
   * For ATOMIC and SYNCHRONOUS edges, recursively calculates downstream start times
   * and propagates constraints back to ensure timing requirements are met.
   *
   * @param vertex_id Vertex to calculate start time for
   * @param earliest_start_time Initial earliest start time from dependencies
   * @return Adjusted earliest start time satisfying all constraints
   *
   * @par ATOMIC Constraint
   * If job A has ATOMIC edge to job B:
   * - B.start >= A.start + A.next_job_offset
   * - A.start >= B.start - A.next_job_offset (propagated back)
   *
   * @par SYNCHRONOUS Constraint
   * If job A has SYNCHRONOUS edge to job B:
   * - B.start == A.start
   * - A.start == B.start (propagated back, forcing same start time)
   *
   * @see calculate_transfer_earliest_start_time()
   * @see calculate_job_earliest_start_time()
   */
  latency_t calculate_earliest_start_time(Vertex vertex_id, latency_t earliest_start_time);

  /**
   * @brief Calculates earliest start time for a transfer job considering channel availability.
   *
   * For each interconnect used by the transfer, finds the earliest time when a channel
   * is available. Accounts for multi-channel interconnects where multiple transfers
   * can occur simultaneously.
   *
   * @param transfer_job Transfer job to calculate start time for
   * @param earliest_start_time Initial earliest start time from dependencies
   * @return Adjusted earliest start time when all interconnect channels are available
   *
   * @par Channel Availability
   * For each interconnect:
   * - Count active transfers at candidate time
   * - If active < channels, time is valid
   * - Otherwise, advance to when next channel becomes free
   */
  latency_t calculate_transfer_earliest_start_time(std::shared_ptr<TransferJob> transfer_job, latency_t earliest_start_time);

  /**
   * @brief Calculates earliest start time for a compute job based on resource occupancy.
   *
   * Finds the earliest time when the parent resource is available, which is after
   * the last occupancy interval ends.
   *
   * @param job Compute job to calculate start time for
   * @param earliest_start_time Initial earliest start time from dependencies
   * @return Adjusted earliest start time when resource is available
   */
  latency_t calculate_job_earliest_start_time(std::shared_ptr<Job> job, latency_t earliest_start_time);

  /**
   * @brief Updates channel availability when a job completes its upstream dependencies.
   *
   * When a job is scheduled, checks each of its upstream jobs to see if all their
   * downstream jobs have been scheduled. If so, releases the channel occupied by
   * the upstream job. Also records stall intervals if the resource was idle between
   * the upstream job's completion and the current job's start.
   *
   * @param vertex_id Vertex that was just scheduled
   *
   * @par Channel Release Logic
   * For each upstream job:
   * 1. Check if all its downstream jobs are scheduled
   * 2. If yes, increment free channels for its resource
   * 3. If resource was at capacity, record stall interval
   *
   * @par Stall Detection
   * A stall occurs when: free_channels == 0 AND upstream_end < current_start
   * The stall interval [upstream_end, current_start) is recorded in resource occupancy.
   */
  void update_source_resource_channels(Vertex vertex_id);

  /**
   * @brief Filters upstream jobs to exclude those on the same resource.
   *
   * Removes upstream jobs that share the same parent resource as the current job,
   * since they don't require channel management (they're on the same resource).
   * Transfer jobs are always kept in the upstream list.
   *
   * @post upstream_jobs_ contains only cross-resource dependencies
   */
  void filter_upstream_jobs();

  /**
   * @brief Checks if two jobs share common hardware resources.
   *
   * Determines whether two jobs would compete for the same resources:
   * - Two compute jobs: Check if they share the same parent resource
   * - Two transfer jobs: Currently returns true (conservative assumption)
   * - Mixed (compute + transfer): Returns true (conservative assumption)
   * - One or both virtual nodes: Returns false
   *
   * @param s_job1 First schedulable job
   * @param s_job2 Second schedulable job
   * @return true if jobs share resources and may need start time recalculation
   *
   * @note Used to determine which jobs need start time updates after scheduling.
   */
  bool share_common_resources(schedulable_job s_job1, schedulable_job s_job2);

 protected:
  /**
   * @brief Core scheduling implementation with scheduling edge and channel support.
   *
   * Implements the main scheduling algorithm:
   * 1. Build undirected graph and filter for scheduling edges
   * 2. Identify scheduling clusters via connected components
   * 3. Build upstream/downstream job maps
   * 4. Initialize channel counts for all resources
   * 5. Filter upstream jobs to exclude same-resource dependencies
   * 6. Main scheduling loop:
   *    - Pop job from priority queue
   *    - Check schedulability (dependencies + channels + scheduling edges)
   *    - Schedule job and recursively schedule scheduling-edge successors
   *    - Update channel availability
   *    - Recalculate start times for jobs sharing resources
   *    - Re-queue unschedulable jobs
   *
   * @return Maximum end time across all scheduled jobs (total execution latency)
   *
   * @par Cluster Detection
   * Uses Boost filtered_graph and connected_components to identify groups of
   * jobs connected by scheduling edges. Jobs in the same cluster may have
   * relaxed dependency requirements.
   *
   * @par Start Time Recalculation
   * After scheduling a job, recalculates start times for all jobs in the queue
   * that share resources with the newly scheduled job, ensuring timing constraints
   * remain satisfied.
   *
   * @see DependencyVertexFilter
   * @see DependencyEdgeFilter
   */
  latency_t schedule_impl() override;
};
#endif