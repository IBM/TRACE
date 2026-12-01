/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file ConflictAwareScheduler.h
 * @brief Resource-aware scheduler that prevents hardware resource conflicts.
 *
 * This file defines the ConflictAwareScheduler class, which extends BareBonesScheduler
 * to respect hardware resource constraints during scheduling. Unlike BareBonesScheduler,
 * which may schedule multiple jobs on the same resource simultaneously, this scheduler
 * tracks resource occupancy and ensures no conflicts occur.
 *
 * Key features:
 * - **Resource conflict avoidance**: Tracks occupancy intervals for all resources
 * - **Interconnect conflict handling**: Prevents simultaneous use of shared interconnects
 * - **Bidirectional interconnect support**: Handles reverse-direction blocking for BI interconnects
 * - **Pipelined operation support**: Accounts for pipeline stages in occupancy calculations
 * - **Destination resource checking**: Ensures target resources are available at data arrival time
 *
 * @par Scheduling Algorithm
 * The scheduler extends BareBonesScheduler's priority queue approach with conflict detection:
 * 1. Pop job with earliest start time from priority queue
 * 2. For compute jobs: Find earliest non-conflicting interval on parent resource
 * 3. For transfer jobs: Find earliest interval where all interconnects and destination are free
 * 4. Mark resources as occupied for the scheduled interval
 * 5. Add successor jobs to queue
 *
 * @see BareBonesScheduler
 * @see BaseScheduler
 * @see Job
 * @see TransferJob
 */

#ifndef RUNTIME_CONFLICTAWARESCHEDULER
#define RUNTIME_CONFLICTAWARESCHEDULER

#include <deque>
#include "../jobs/job.h"
#include "BareBonesScheduler.h"
#include "BaseScheduler.h"

/**
 * @brief Checks if a proposed time interval overlaps with any existing occupancy intervals.
 *
 * This utility function determines whether a new job's time interval [start, end) would
 * conflict with any intervals in the provided occupancy set. The function assumes the
 * occupancy intervals are sorted (as guaranteed by std::multiset).
 *
 * @param interconnect_occupancy_intervals Sorted set of existing occupancy intervals
 * @param start Start time of the proposed interval (inclusive)
 * @param end End time of the proposed interval (exclusive)
 * @return true if the proposed interval overlaps with any existing interval
 * @return false if the proposed interval is conflict-free
 *
 * @par Overlap Detection
 * Two intervals [s1, e1) and [s2, e2) overlap if: s1 < e2 AND s2 < e1
 *
 * @par Example
 * @code{.cpp}
 * std::multiset<Interval> occupancy = {{0, 10}, {20, 30}};
 * bool conflict1 = overlaps(occupancy, 5, 15);   // true (overlaps with [0,10))
 * bool conflict2 = overlaps(occupancy, 10, 20);  // false (no overlap)
 * bool conflict3 = overlaps(occupancy, 25, 35);  // true (overlaps with [20,30))
 * @endcode
 */
bool overlaps(const std::multiset<Interval>& interconnect_occupancy_intervals, latency_t start, latency_t end);

/**
 * @brief Finds the earliest conflict-free time interval for a transfer job.
 *
 * This function searches for the earliest time window where:
 * 1. All required interconnects are available for the entire transfer duration
 * 2. The destination resource is not occupied at the data arrival time
 *
 * The search starts at earliest_start_time and advances through time, jumping to
 * the end of conflicting intervals to efficiently find a valid slot.
 *
 * @param interconnect_occupancy_intervals Union of occupancy intervals from all required interconnects
 * @param destination_resource Target resource node where data will arrive
 * @param earliest_start_time Minimum start time (based on predecessor completion)
 * @param duration Total latency of the transfer job
 * @return Interval representing the earliest valid [start, end) time window
 *
 * @par Algorithm
 * 1. Start at earliest_start_time
 * 2. Check if interval [t, t+duration) is conflict-free
 * 3. If conflicts exist, jump to the end of the earliest conflicting interval
 * 4. Repeat until a valid interval is found
 *
 * @par Example
 * @code{.cpp}
 * std::multiset<Interval> occupancy = {{0, 10}, {15, 25}};
 * auto dest_resource = system->get_resource("node0.cluster");
 * // Call with occupancy set, destination, start time 0, duration 5
 * auto interval = find_earliest_valid_transfer_interval(occupancy, dest_resource, 0, 5);
 * // Returns [10, 15) - first gap after initial occupancy
 * @endcode
 *
 * @see overlaps()
 * @see ResourceNode::is_occupied_at()
 */
Interval find_earliest_valid_transfer_interval(const std::multiset<Interval>& interconnect_occupancy_intervals,
                                               std::shared_ptr<ResourceNode> destination_resource, latency_t earliest_start_time,
                                               latency_t duration);

/**
 * @brief Finds the earliest conflict-free time interval for a compute job.
 *
 * This function searches for the earliest time window where the required resource
 * node is available for the entire job duration. The search starts at earliest_start_time
 * and advances through time, jumping to the end of conflicting intervals.
 *
 * @param resource_occupancy_intervals Occupancy intervals of the required resource node
 * @param earliest_start_time Minimum start time (based on predecessor completion)
 * @param duration Total latency of the compute job
 * @return Interval representing the earliest valid [start, end) time window
 *
 * @par Algorithm
 * 1. Start at earliest_start_time
 * 2. Check if interval [t, t+duration) is conflict-free
 * 3. If conflicts exist, jump to the end of the earliest conflicting interval
 * 4. Repeat until a valid interval is found
 *
 * @par Example
 * @code{.cpp}
 * auto resource = job->resource()->parent();
 * auto occupancy = resource->occupancyIntervals();
 * // Call with occupancy set, start time 100, duration 50
 * auto interval = find_earliest_valid_compute_interval(occupancy, 100, 50);
 * // Returns earliest [start, start+50) interval after time 100
 * @endcode
 *
 * @see overlaps()
 */
Interval find_earliest_valid_compute_interval(const std::multiset<Interval>& resource_occupancy_intervals, latency_t earliest_start_time,
                                              latency_t duration);

/**
 * @class ConflictAwareScheduler
 * @brief Resource-aware scheduler that prevents hardware conflicts during execution.
 *
 * ConflictAwareScheduler extends BareBonesScheduler to track and respect hardware
 * resource constraints. It maintains occupancy intervals for all resources and
 * interconnects, ensuring that no two jobs use the same resource simultaneously.
 *
 * @par Key Differences from BareBonesScheduler
 * - **Resource tracking**: Maintains occupancy intervals for all resources
 * - **Conflict detection**: Checks for resource conflicts before scheduling
 * - **Interval finding**: Searches for earliest conflict-free time slots
 * - **Bidirectional handling**: Blocks reverse direction for BI interconnects
 *
 * @par Scheduling Behavior
 * For **compute jobs**:
 * - Checks parent resource occupancy (e.g., cluster containing the Op)
 * - Finds earliest non-conflicting interval
 * - Marks resource as occupied (accounting for pipeline stages)
 *
 * For **transfer jobs**:
 * - Collects occupancy from all required interconnects
 * - Checks destination resource availability at arrival time
 * - Finds earliest interval where all resources are free
 * - Marks all interconnects as occupied
 * - For BI interconnects, also marks reverse direction as occupied
 *
 * @par Pipeline Stage Handling
 * When marking resources as occupied, the scheduler accounts for pipeline stages:
 * - Occupancy end = start + duration - pipeline_stages
 * - This allows pipelined operations to release resources earlier
 * - Note that this is strange definition of pipelining. Needs to be made more
 * standard later.
 *
 * @par Example Usage
 * @code{.cpp}
 * // Create conflict-aware scheduler
 * ConflictAwareScheduler scheduler(layer_job_graph.get_base_graph());
 *
 * // Schedule all jobs with resource conflict avoidance
 * latency_t total_latency = scheduler.schedule();
 * std::cout << "Conflict-free execution time: " << total_latency << " cycles\n";
 *
 * // Access resource occupancy information
 * for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
 *     auto job = std::dynamic_pointer_cast<Job>(graph[v]);
 *     if (job && job->resource()) {
 *         auto occupancy = job->resource()->parent()->occupancyIntervals();
 *         std::cout << "Resource " << job->resource()->getResourcePath()
 *                   << " has " << occupancy.size() << " occupancy intervals\n";
 *     }
 * }
 * @endcode
 *
 * @see BareBonesScheduler
 * @see BaseScheduler
 * @see Job
 * @see TransferJob
 * @see ResourceNode::occupancyIntervals()
 * @see InterconnectEdge::occupancyIntervals()
 */
class ConflictAwareScheduler : public BareBonesScheduler {
  using BareBonesScheduler::BareBonesScheduler;

 public:
  /**
   * @brief Schedules a single job with resource conflict avoidance.
   *
   * Overrides BareBonesScheduler::schedule_job() to add resource conflict detection
   * and avoidance. The method handles three cases:
   *
   * 1. **Non-Job vertices** (e.g., I/O layers): Scheduled immediately with zero latency
   * 2. **TransferJob vertices**: Finds earliest conflict-free interval for all interconnects
   * 3. **Regular Job vertices**: Finds earliest conflict-free interval on parent resource
   *
   * @param vertex_id Vertex to schedule
   * @return Vector of new schedulable jobs (successors with all dependencies satisfied)
   *
   * @throws errors::Runtime If job is neither a transfer job nor a compute job
   *
   * @par Transfer Job Scheduling
   * For TransferJob vertices:
   * 1. Compute total transfer latency: num_transfers * base_latency
   * 2. Collect occupancy intervals from all required interconnects
   * 3. Find earliest interval where all interconnects and destination are free
   * 4. Mark all interconnects as occupied for the scheduled interval
   * 5. For BI interconnects, also mark reverse direction as occupied
   * 6. Return successor jobs that are now schedulable
   *
   * @par Compute Job Scheduling
   * For regular Job vertices:
   * 1. Get parent resource (e.g., cluster containing the Op)
   * 2. Compute job latency from Op resource
   * 3. Find earliest non-conflicting interval on parent resource
   * 4. Mark parent resource as occupied (accounting for pipeline stages)
   * 5. Return successor jobs that are now schedulable
   *
   * @par Pipeline Stage Handling
   * Resources are marked as occupied for: duration - pipeline_stages
   * This allows pipelined operations to release resources before full completion.
   *
   * @par Example
   * @code{.cpp}
   * ConflictAwareScheduler scheduler(graph);
   * auto new_jobs = scheduler.schedule_job(vertex_id);
   * for (const auto& job : new_jobs) {
   *     std::cout << "Job " << job.vertex_id << " is now schedulable at time "
   *               << job.earliest_start_time << "\n";
   * }
   * @endcode
   *
   * @see BareBonesScheduler::schedule_job()
   * @see find_earliest_valid_transfer_interval()
   * @see find_earliest_valid_compute_interval()
   */
  std::vector<schedulable_job> schedule_job(Vertex vertex_id) override;
};

#endif