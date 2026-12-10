/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "job.h"
#include <ghl/cereal/cereal.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <magic_enum/magic_enum.hpp>
#include "../system/edge.h"
#include "../system/op.h"
#include "../system/resource_node.h"

py::dict Job::dict() {
  py::dict dict = VirtualNode::dict();
  dict["node_type"] = "Job";
  dict["width"] = width_;
  auto latency = getLatency();
  dict["base_latency"] = latency.true_job_latency.value();
  dict["latency"] = latency.true_job_latency.value();
  dict["next_job_offset"] = latency.next_job_offset.value();
  if (resource_ != nullptr) {
    dict["resource"] = resource_->getResourcePath();
    if (auto op = std::dynamic_pointer_cast<Op>(resource_); op->staging())
      dict["next_job_offset"] = latency.true_job_latency.value();
  } else
    dict["resource"] = "None";
  return dict;
}

void Job::reset_scheduling_state() {
  VirtualNode::reset_scheduling_state();
  if (resource_)
    resource_->reset_occupancy_intervals();
}

void TransferJob::reset_scheduling_state() {
  VirtualNode::reset_scheduling_state();
  for (const auto& resource : resource_nodes_)
    resource->reset_occupancy_intervals();
  for (const auto& interconnect : interconnect_resources_)
    interconnect->reset_occupancy_intervals();
}

py::dict TransferJob::dict() {
  py::dict dict = Job::dict();
  dict["node_type"] = "TransferJob";
  dict["latency"] = (getLatency().true_job_latency * (int)ceil((float)static_cast<int>(width()) / interconnectBandwidth())).value();
  dict["next_job_offset"] = (getLatency().next_job_offset * (int)ceil((float)static_cast<int>(width()) / interconnectBandwidth())).value();
  if (resourceSrc())
    dict["resource_src"] = resourceSrc()->getResourcePath();
  else
    dict["resource_src"] = nullptr;
  if (resourceSink())
    dict["resource_sink"] = resourceSink()->getResourcePath();
  else
    dict["resource_sink"] = nullptr;
  return dict;
};

std::string prefix_before_last_dot(const std::string& s) {
  auto pos = s.rfind('.');  // find the last dot
  return (pos != std::string::npos) ? s.substr(0, pos) : s;
}

/**
 * @brief Merges the latencies in sequence
 * @param latency_groups A vector of pairs in which latencies are given with the lowest common resource they share
 * For example, a transfer job starts from a mesh and connected to a bus in fabric 0 and another bus in fabric 1 and the system
 * consists of mesh, fabric 0, and fabric 1. Latency groups would start with n pairs of elements, indicating that n interconnects
 * are used for the transfer in total. Assume that n_1 of these interconnects are in the span of the mesh, n_2 and n_3 of them are in the
 * span of fabric 0 and fabric_1 respectively. This function will calculate these spans, and modify latency_groups such that at the end
 * latency groups will consist of 3 elements: {Mesh, `<accumulated latency in mesh>`}, {Fabric_0, `<accumulated latency in fabric_0>`},
 * {fabric_1, `<accumulated latency in fabric_1>`} If the function is re-called, latency groups will consist of 1 element: {whole system,
 * `<accumulated total latency>`} If the latency groups have one element, it means that the accumulated latency of all the interconnects
 * that are responsible from this transfer job is computed. Return the latency now.
 */
void merge_latency_groups(std::vector<std::pair<std::shared_ptr<ResourceNode>, latency_t>>& latency_groups) {

  int deepest_resource_level = 0;
  int i = 0;
  while (i < latency_groups.size()) {
    std::string resource_path = latency_groups[i].first->getResourcePath();
    int level = std::count(resource_path.begin(), resource_path.end(), '.');
    deepest_resource_level = std::max(deepest_resource_level, level);
    i++;
  }

  i = 0;
  while (i < latency_groups.size()) {
    std::string resource_path = latency_groups[i].first->getResourcePath();
    int level = std::count(resource_path.begin(), resource_path.end(), '.');
    if (level < deepest_resource_level) {  // do not process the resources that are not deep enough
      i++;
      continue;
    }
    std::string curr_prefix = prefix_before_last_dot(latency_groups[i].first->getResourcePath());
    std::vector<latency_t> latencies{latency_groups[i].second};
    int j = i + 1;
    while (j < latency_groups.size() && prefix_before_last_dot(latency_groups[j].first->getResourcePath()) == curr_prefix) {
      latencies.push_back(latency_groups[j].second);
      j++;
    }

    // need to get the resourcenode from curr_prefix, to execute its latency function
    // curr prefix and calculated latency is added to the new_latency_groups
    if (j > i + 1) {
      latency_groups.erase(latency_groups.begin() + i + 1, latency_groups.begin() + j);
    }
    latency_groups[i].second = latency_groups[i].first->accumulate_transfer_latency(latencies);  // should be the calculated latency
    if (level > 0) {                                                                             // there exists a parent to move
      latency_groups[i].first = latency_groups[i].first->parent();
    }
    i++;
  }
}

JobLatencies Job::getLatency() const {
  for (const auto& tensor_size : this->tensorSizes())
    for (const SymDim& dim : tensor_size)
      if (static_cast<int>(dim) == 0) {
        spdlog::trace("0 dimension, scheduling as noop");
        return JobLatencies(0, 0, 0);
      }
  auto op_resource = std::dynamic_pointer_cast<Op>(this->resource());
  latency_t true_job_latency = op_resource->latency(shared_from_this());
  int pipeline_stages = op_resource->pipelineStages();
  latency_t next_job_offset = (op_resource->pipelineStages() != 0) ? op_resource->pipelineStages() : true_job_latency;
  return JobLatencies(true_job_latency, next_job_offset, pipeline_stages);
}

/**
 * @brief Computes the latency of the transfer job
 * Obtains latency groups from interconnects of this transfer job. Then invokes merge_latency_groups (see above) until
 * all latency groups are merged into one.
 */
JobLatencies TransferJob::getLatency() const {
  for (const auto& tensor_size : this->tensorSizes())
    for (const SymDim& dim : tensor_size)
      if (static_cast<int>(dim) == 0) {
        spdlog::trace("0 dimension, scheduling as noop");
        return JobLatencies(0, 0, 0);
      }
  if (interconnect_resources_.empty()) {
    throw errors::Runtime("Transfer job has no interconnects");
  }
  // single interconnect will lead to its own latency
  else if (interconnect_resources_.size() == 1) {
    latency_t true_job_latency = interconnect_resources_[0]->latency(shared_from_this());
    latency_t next_job_offset =
        (interconnect_resources_[0]->pipelineStages() != 0) ? interconnect_resources_[0]->pipelineStages() : true_job_latency;
    return JobLatencies(true_job_latency, next_job_offset, interconnect_resources_[0]->pipelineStages());
  }
  // we need to calculate the cumulative latency of multiple interconnects

  // latency groups are a sequence of interconnects sharing common resourcenodes in their spans
  // cumulative latency should be calculated by the rule defined in the resourcenode definition
  std::vector<std::pair<std::shared_ptr<ResourceNode>, latency_t>> latency_groups;
  latency_groups.reserve(interconnect_resources_.size());
  for (const auto& interconnect : interconnect_resources_) {
    if (interconnect->pipelineStages() != 0)
      throw errors::NotImplemented("Transfer jobs involving pipelined interconnects not implemented yet");
    latency_groups.emplace_back(interconnect->get_spanning_resource(), interconnect->latency(shared_from_this()));
  }

  // we should accumulate latencies for each latency group until all groups are merged into one single group
  while (latency_groups.size() > 1) {
    merge_latency_groups(latency_groups);
  }
  return JobLatencies(latency_groups[0].second, latency_groups[0].second, 0);
}

int TransferJob::interconnectBandwidth() const {
  int min_width = std::numeric_limits<int>::max();
  for (const auto& interconnect : interconnect_resources_) {
    min_width = std::min(min_width, interconnect->width());
  }
  return min_width;
}

SERIALIZE_CHILD(Job, VirtualNode, CEREAL_NVP(width_), CEREAL_NVP(startTime()), CEREAL_NVP(endTime()), CEREAL_NVP(resource_))
CEREAL_REGISTER_DYNAMIC_INIT(job)