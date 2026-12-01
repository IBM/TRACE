/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "BareBonesScheduler.h"
#include <numeric>
#include <typeinfo>
#include "../jobs/job.h"
#include "../layer_job_graph/edge.h"
#include "../system/op.h"
namespace b = boost;

bool BareBonesScheduler::is_job_schedulable(Vertex vertex_id) {
  return b::in_degree(vertex_id, graph_) == n_inputs_scheduled_[vertex_id];
}

std::vector<schedulable_job> BareBonesScheduler::new_candidate_jobs(Vertex vertex_id, latency_t start_time, latency_t end_time) {
  std::vector<schedulable_job> new_candidate_jobs;
  is_scheduled_[vertex_id] = true;
  for (Edge edge : b::make_iterator_range(boost::out_edges(vertex_id, graph_))) {
    latency_t earliest_start_time = end_time;  // By default, the start time for the next node is the pipelined end time of this job
    if (std::static_pointer_cast<Dependency>(graph_[edge])->schedulingDependencyType() == SchedulingDependencyType::SYNCHRONOUS)
      earliest_start_time = start_time;  // If the edge is synchronous, the start time must be the same time as this job
    Vertex output_vertex_index = b::target(edge, graph_);
    n_inputs_scheduled_[output_vertex_index]++;
    // If the new node is a job, and this op requires the entire input to be staged (e.g. layernorm), use the true job end time
    // not the pipelined end time
    if (const auto& job = job_cache_[output_vertex_index])
      // !op makes Transferjobs ignore this staging requirement, which means that transfer jobs and by extension interconnects
      // ignore this possible staging requirement. It is unclear if an interconnect would ever need all of the outputs to be
      // finished.
      if (auto op = std::dynamic_pointer_cast<Op>(job->resource()); op && op->staging() == true)
        if (const auto& this_job = job_cache_[vertex_id])
          earliest_start_time = this_job->endTime();
    earliest_start_time_[output_vertex_index] = std::max(earliest_start_time_[output_vertex_index], earliest_start_time);
    if (BareBonesScheduler::is_job_schedulable(output_vertex_index))
      new_candidate_jobs.push_back({output_vertex_index, earliest_start_time_[output_vertex_index], false});
  }
  return new_candidate_jobs;
}

std::vector<schedulable_job> BareBonesScheduler::schedule_job(Vertex vertex_id) {
  const auto& job = job_cache_[vertex_id];
  if (job == nullptr) {
    spdlog::trace("Non Job Vertex {} scheduled at time {} ...", vertex_id, earliest_start_time_[vertex_id]);
    return new_candidate_jobs(vertex_id, earliest_start_time_[vertex_id], earliest_start_time_[vertex_id]);
  }
  if (auto op_resource = std::dynamic_pointer_cast<Op>(job->resource()); op_resource != nullptr) {
    JobLatencies latencies = job->getLatency();
    job->time(Interval(earliest_start_time_[vertex_id], earliest_start_time_[vertex_id] + latencies.true_job_latency));
    spdlog::trace("Job {} scheduled with StatefulResource from {} to {}", vertex_id, earliest_start_time_[vertex_id],
                  earliest_start_time_[vertex_id] + latencies.true_job_latency);
    return new_candidate_jobs(vertex_id, job->startTime(), job->startTime() + latencies.next_job_offset);
  } else {  // it is a transfer job
    const auto& transfer_job = transfer_cache_[vertex_id];
    if (transfer_job == nullptr)
      throw errors::Runtime("What is this job if it is not a transfer job?");
    std::vector<SymDim> tensor_size = transfer_job->tensorSizes()[0];
    auto transfer_width = transfer_job->width().resolve();
    int transfer_bandwidth = transfer_job->interconnectBandwidth();
    int num_transfers = transfer_width / transfer_bandwidth + ((transfer_width % transfer_bandwidth != 0) ? 1 : 0);
    JobLatencies transfer_latencies = transfer_job->getLatency();
    latency_t end_time = earliest_start_time_[vertex_id] + num_transfers * transfer_latencies.true_job_latency;
    transfer_job->time(Interval(earliest_start_time_[vertex_id], end_time));
    spdlog::trace("Job {} scheduled with MeshTransferJob from {} to {}", vertex_id, earliest_start_time_[vertex_id], end_time);
    return new_candidate_jobs(vertex_id, transfer_job->startTime(), transfer_job->startTime() + transfer_latencies.next_job_offset);
  }
};

void BareBonesScheduler::init_root_candidates() {
  const auto n = b::num_vertices(graph_);
  job_cache_.assign(n, nullptr);
  transfer_cache_.assign(n, nullptr);
  is_scheduled_.assign(n, false);
  n_inputs_scheduled_.assign(n, 0);
  earliest_start_time_.assign(n, 0);
  end_time_.assign(n, 0);
  for (Vertex vertex_id : b::make_iterator_range(boost::vertices(graph_))) {
    job_cache_[vertex_id] = std::dynamic_pointer_cast<Job>(graph_[vertex_id]);
    transfer_cache_[vertex_id] = std::dynamic_pointer_cast<TransferJob>(graph_[vertex_id]);
    if (boost::in_degree(vertex_id, graph_) == 0)
      schedulable_candidate_jobs_.push({vertex_id, 0, false});
  }
}

latency_t BareBonesScheduler::schedule_impl() {
  spdlog::debug("Scheduling...");
  latency_t max_end_time = 0;

  while (!schedulable_candidate_jobs_.empty()) {
    schedulable_job vertex = schedulable_candidate_jobs_.top();
    Vertex v = vertex.vertex_id;
    schedulable_candidate_jobs_.pop();
    if (is_job_schedulable(v)) {
      auto new_candidate_jobs = schedule_job(v);
      for (const auto& new_candidate_job : new_candidate_jobs)
        schedulable_candidate_jobs_.push(new_candidate_job);
      is_scheduled_[v] = true;

      if (const auto& job = job_cache_[vertex.vertex_id]) {
        max_end_time = std::max(job->endTime(), max_end_time);
      }
    } else {
      schedulable_candidate_jobs_.push(vertex);
    }
  }
  spdlog::debug("Finished scheduling all jobs.");

  return max_end_time;
}

latency_t BareBonesScheduler::schedule() {
  init_root_candidates();
  return schedule_impl();
}

void BareBonesScheduler::reset_scheduling_states() {
  for (Vertex vertex_id : b::make_iterator_range(boost::vertices(graph_)))
    std::dynamic_pointer_cast<VirtualNode>(graph_[vertex_id])->reset_scheduling_state();
}

latency_t BareBonesScheduler::schedule_restricted(std::unordered_set<std::string> const& model_prefix) {
  // Ensure caches are populated (in case schedule() was never called first).
  if (job_cache_.empty())
    init_root_candidates();

  const auto n = b::num_vertices(graph_);
  is_scheduled_.assign(n, false);
  n_inputs_scheduled_.assign(n, 0);
  earliest_start_time_.assign(n, 0);
  end_time_.assign(n, 0);

  for (Vertex vertex_id : b::make_iterator_range(boost::vertices(graph_))) {
    auto node = std::dynamic_pointer_cast<VirtualNode>(graph_[vertex_id]);
    node->time(Interval(-1, -1));
    const std::string& name = node->mapping();
    auto pos = name.find('#');
    std::string prefix;
    if (pos != std::string::npos)
      prefix = name.substr(0, pos);
    if (model_prefix.contains(prefix) && boost::in_degree(vertex_id, graph_) == 0)
      schedulable_candidate_jobs_.push({vertex_id, 0, false});
  }
  return schedule_impl();
}