/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "edge.h"
#include "../jobs/job.h"
#include "../utils/latency_bindings.h"
#include "resource_node.h"

std::shared_ptr<InterconnectEdge> InterconnectEdge::cloneResource() const {
  auto cloned = std::make_shared<InterconnectEdge>(src_, trg_, name_, type_, interconnect_edge_type_, width_, base_latency_,
                                                   pipeline_stages_, latency_lambda_, staging_, dynamic_energy_, static_energy_, gatable_,
                                                   following_edge_type_, report_category_, channels_);
  return cloned;
}

std::shared_ptr<InterconnectEdge> InterconnectEdge::cloneResource(int global_src, int global_trg) const {
  auto cloned = std::make_shared<InterconnectEdge>(global_src, global_trg, name_, type_, interconnect_edge_type_, width_, base_latency_,
                                                   pipeline_stages_, latency_lambda_, staging_, dynamic_energy_, static_energy_, gatable_,
                                                   following_edge_type_, report_category_, channels_);
  return cloned;
}

/**
 * @returns base latency if no lambda latency is defined, otherwise, computes the result of the lambda function
 * lambda function runs in python, very interesting but it works
 */
latency_t InterconnectEdge::latency(const std::shared_ptr<const TransferJob>& job) {
  for (const auto& tensor_size : job->tensorSizes())
    for (const SymDim& dim : tensor_size)
      if (static_cast<int>(dim) == 0) {
        spdlog::trace("0 dimension, scheduling as noop");
        return 0;
      }
  if (latency_lambda_.empty())
    return base_latency_;
  else {
    if (job) {
      auto it = job_latencies_.find(job);
      if (it != job_latencies_.end())
        return it->second;
    }
    py::dict globals = py::globals();
    // Using `this` with a reference policy.
    globals["interconnect"] = py::cast(this, py::return_value_policy::reference);
    globals["job"] = py::cast(job, py::return_value_policy::reference);
    try {
      py::exec(latency_lambda_, globals);
    } catch (const pybind11::error_already_set& e) {
      spdlog::error("Python error in latency lambda for job {} #{}", job->mapping(), job->id());
      throw;
    }
    if (!globals.contains("result"))
      throw errors::Key(std::format("Latency lambda did not set result for job {} #{}", job->mapping(), job->id()));

    latency_t result = globals["result"].cast<latency_t>();
    if (job)
      job_latencies_[job] = result;
    globals["job"] = py::none();
    globals["interconnect"] = py::none();
    globals["result"] = py::none();
    return result;
  }
}

std::shared_ptr<ResourceNode> InterconnectEdge::get_spanning_resource() const {
  auto commonPrefix = [](const std::string& s1, const std::string& s2) -> std::string {
    std::istringstream ss1(s1), ss2(s2);
    std::string num1, num2, result;
    bool first = true;
    while (std::getline(ss1, num1, '.') && std::getline(ss2, num2, '.')) {
      if (num1 != num2)
        break;

      if (!first)
        result += ".";
      result += num1;
      first = false;
    }
    return result;
  };

  auto common_ancestor_path = commonPrefix(prev_resource_->getResourcePath(), next_resource_->getResourcePath());
  std::shared_ptr<ResourceNode> current_resource = prev_resource_;
  while (current_resource->getResourcePath() != common_ancestor_path) {
    current_resource = current_resource->parent();
  }
  return current_resource;
}

std::string InterconnectEdge::to_string() const {
  return prev_resource_->getResourcePath() + "<" + name() + ">" + next_resource_->getResourcePath();
}