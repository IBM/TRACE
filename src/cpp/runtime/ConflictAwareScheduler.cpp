/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "ConflictAwareScheduler.h"
#include <numeric>
#include <set>
#include <typeinfo>
#include "../jobs/job.h"
#include "../system/op.h"
namespace b = boost;

bool overlaps(const std::multiset<Interval>& interconnect_occupancy_intervals, latency_t start, latency_t end) {
  for (const auto& [s, e] : interconnect_occupancy_intervals) {
    if (e <= start)
      continue;  // ends before new interval
    if (s >= end)
      break;      // starts after new interval
    return true;  // overlap
  }
  return false;
}

Interval find_earliest_valid_transfer_interval(const std::multiset<Interval>& interconnect_occupancy_intervals,
                                               std::shared_ptr<ResourceNode> destination_resource, latency_t earliest_start_time,
                                               latency_t duration) {
  latency_t t = earliest_start_time;
  while (true) {
    latency_t end = t + duration;

    if (!overlaps(interconnect_occupancy_intervals, t, end) && !(destination_resource->is_occupied_at(end))) {
      return Interval(t, end);
    }

    // Find the earliest time after t when all conflicts clear; jump to the end of
    // the earliest overlapping interval rather than advancing by one cycle at a time.
    latency_t next_t = t + 1;
    for (const auto& [s, e] : interconnect_occupancy_intervals) {
      if (e <= t)
        continue;
      if (s >= end)
        break;  // set is sorted: no further intervals can overlap [t, end)
      next_t = std::max(next_t, e);
    }
    t = next_t;
  }
}

Interval find_earliest_valid_compute_interval(const std::multiset<Interval>& resource_occupancy_intervals, latency_t earliest_start_time,
                                              latency_t duration) {
  latency_t t = earliest_start_time;
  while (true) {
    latency_t end = t + duration;
    if (!overlaps(resource_occupancy_intervals, t, end)) {
      return Interval(t, end);
    }
    // Jump to the end of the earliest overlapping interval.
    latency_t next_t = t + 1;
    for (const auto& [s, e] : resource_occupancy_intervals) {
      if (e <= t)
        continue;
      if (s >= end)
        break;  // set is sorted: no further intervals can overlap [t, end)
      next_t = std::max(next_t, e);
    }
    t = next_t;
  }
}

std::vector<schedulable_job> ConflictAwareScheduler::schedule_job(Vertex vertex_id) {
  if (job_cache_[vertex_id] == nullptr) {
    spdlog::trace("Non Job Vertex {} scheduled at time {} ...", vertex_id, earliest_start_time_[vertex_id]);
    return new_candidate_jobs(vertex_id, earliest_start_time_[vertex_id], earliest_start_time_[vertex_id]);
  }
  latency_t earliest_start_time = earliest_start_time_[vertex_id];
  if (const auto& job = transfer_cache_[vertex_id]) {  // it is a transfer job
    auto transfer_width = job->width().resolve();
    int num_transfers = transfer_width / job->interconnectBandwidth() + ((transfer_width % job->interconnectBandwidth() != 0) ? 1 : 0);
    JobLatencies transfer_latencies = job->getLatency();
    latency_t total_transfer_latency = num_transfers * transfer_latencies.true_job_latency;
    latency_t total_next_job_offset = num_transfers * transfer_latencies.next_job_offset;
    // first, check the destination resource occupancy
    std::multiset<Interval> interconnect_occupancy_intervals;
    for (auto& interconnect : job->interconnectResources()) {
      interconnect_occupancy_intervals.insert(interconnect->occupancyIntervals().begin(), interconnect->occupancyIntervals().end());
    }
    auto earliest_available_interval = find_earliest_valid_transfer_interval(interconnect_occupancy_intervals, job->resourceSink(),
                                                                             earliest_start_time, total_transfer_latency);
    for (auto& interconnect : job->interconnectResources()) {
      interconnect->occupancyIntervals().emplace(
          earliest_available_interval.start(),
          earliest_available_interval.start() + total_transfer_latency - transfer_latencies.pipeline_stages);  // mark as occupied
      // we also need to mark the reverse direction if the interconnect type is bi
      if (interconnect->interconnectEdgeType() == InterconnectEdgeType::BI) {
        interconnect->reverse()->occupancyIntervals().emplace(earliest_available_interval.start(), earliest_available_interval.end());
      }
    }
    job->time(earliest_available_interval);
    spdlog::trace("Job {} scheduled with TransferJob from {} to {}", vertex_id, earliest_available_interval.start(),
                  earliest_available_interval.end());
    earliest_start_time_[vertex_id] = job->startTime();
    return new_candidate_jobs(vertex_id, earliest_available_interval.start(), earliest_available_interval.start() + total_next_job_offset);
  }

  else if (const auto& job = job_cache_[vertex_id]) {  // it is a compute job
    auto op_resource = std::dynamic_pointer_cast<Op>(job->resource());
    auto parent_resource = std::dynamic_pointer_cast<ResourceNode>(job->resource()->parent());
    latency_t true_job_latency = op_resource->latency(job);
    auto earliest_available_interval =
        find_earliest_valid_compute_interval(parent_resource->occupancyIntervals(), earliest_start_time, true_job_latency);
    parent_resource->occupancyIntervals().emplace(
        earliest_available_interval.start(),
        earliest_available_interval.start() + true_job_latency - op_resource->pipelineStages());  // mark resource as occupied
    job->time(Interval(earliest_available_interval.start(), earliest_available_interval.start() + true_job_latency));
    spdlog::trace("Job {} scheduled with StatefulResource from {} to {}", vertex_id, earliest_available_interval.start(),
                  earliest_available_interval.start() + true_job_latency);
    earliest_start_time_[vertex_id] = job->startTime();
    auto next_job_offset = (op_resource->pipelineStages() != 0) ? op_resource->pipelineStages() : true_job_latency;
    return new_candidate_jobs(vertex_id, earliest_available_interval.start(), earliest_available_interval.start() + next_job_offset);
  }

  else {
    throw errors::Runtime("Job is neither a transfer job nor a compute job.");
  }
};
