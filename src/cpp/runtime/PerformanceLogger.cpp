/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "PerformanceLogger.h"
#include <filesystem>
#include "../jobs/job.h"
#include "../layer_job_graph/layer_job_graph.h"
#include "../system/edge.h"
#include "../system/op.h"
#include "../system/system.h"
#include "../utils/yaml_wrappers.h"

/**
 * @brief Recursively navigates a YAML hierarchy using a dot-separated path.
 *
 * This helper function traverses nested YAML maps by recursively descending through
 * path components. It creates intermediate nodes as needed, enabling the construction
 * of hierarchical YAML structures from flat dot-separated resource paths.
 *
 * For example, given path ["node0", "cluster", "vmm"], it navigates:
 * root["node0"]["cluster"]["vmm"], creating any missing intermediate nodes.
 *
 * @param root The current YAML node to navigate from
 * @param path A range of path components (e.g., from splitting "node0.cluster.vmm" by '.')
 * @return The YAML node at the end of the path (leaf node for single component, recursive result otherwise)
 *
 * @par Recursion
 * - Base case: path.size() == 1, return root[path[0]]
 * - Recursive case: return recurse_path(root[path[0]], remaining_path)
 *
 * @note This function creates YAML nodes on-demand if they don't exist
 */
YAML::Node recurse_path(YAML::Node root, auto path) {
  if (path.size() > 1)
    return recurse_path(root[path[0]], std::ranges::subrange(path.begin() + 1, path.end()));
  else
    return root[path[0]];
}

/**
 * @brief Converts a set of time intervals to a YAML sequence node.
 *
 * This helper function serializes a set of Interval objects into a YAML sequence
 * where each interval is represented as a flow-style [start, end] pair. The output
 * format is compact and suitable for representing active cycle ranges in the
 * performance report.
 *
 * @param cycles Set of time intervals to serialize (typically from active_cycles_ map)
 * @return YAML sequence node containing [start, end] pairs in flow style
 *
 * @par Output Format
 * For intervals {[0,100], [200,300]}, produces:
 * @code{.yaml}
 * [[0, 100], [200, 300]]
 * @endcode
 *
 * @note Flow style (inline format) is used for compactness in the output file
 * @note The input set is already sorted by Interval's natural ordering
 */
YAML::Node make_active_cycles_node(const std::set<Interval>& cycles) {
  YAML::Node sequence(YAML::NodeType::Sequence);
  for (const auto& interval : cycles) {
    YAML::Node range(YAML::NodeType::Sequence);
    range.SetStyle(YAML::EmitterStyle::Flow);
    range.push_back(interval.start());
    range.push_back(interval.end());
    sequence.push_back(range);
  }
  return sequence;
}

// PerformanceLogger aggregates resource and transfer job metrics and renders them to YAML.
void PerformanceLogger::run(const std::string& path, bool concat_active_time) {
  // Gather all entities and their activity windows before writing them out.
  this->populate_stateful_resources();
  this->populate_interconnect_edges();
  this->populate_active_cycles_for_resources(concat_active_time);
  this->populate_active_cycles_for_transfers(concat_active_time);

  YAML::Node root(YAML::NodeType::Map);
  for (auto& [key, value] : this->stateful_resources_) {
    populate_resource_yaml(root, value);
  }

  for (auto& [key, value] : this->interconnect_edges_) {
    populate_transfer_yaml(root, value);
  }

  YAML::Emitter emitter;
  emitter << root;
  std::filesystem::path p(path);
  if (p.has_parent_path())
    std::filesystem::create_directories(p.parent_path());
  std::ofstream file(path);
  file << emitter.c_str() << std::endl;
  spdlog::debug("Exported {}...", path);
}

void PerformanceLogger::populate_stateful_resources() {
  // Iterate system graph nodes and register each distinct stateful resource.
  std::shared_ptr<System> system = graph_->system();
  auto system_graph = system->graph()->graph();
  for (auto v : b::make_iterator_range(b::vertices(system_graph))) {
    auto resource = std::dynamic_pointer_cast<ResourceNode>(system_graph[v]);
    assert(resource != nullptr);
    for (auto op : resource->ops()) {
      std::string resource_name = op->getResourceName();
      assert(!this->stateful_resources_.contains(resource_name));
      this->stateful_resources_.emplace(resource_name, op);
      this->active_cycles_.emplace(resource_name, std::set<Interval>());
    }
  }
}
void PerformanceLogger::populate_interconnect_edges() {
  // Iterate system graph nodes and register each distinct interconnect.
  std::shared_ptr<System> system = graph_->system();
  auto system_graph = system->graph()->graph();
  for (auto e : b::make_iterator_range(b::edges(system_graph))) {
    auto edge = std::dynamic_pointer_cast<InterconnectEdge>(system_graph[e]);
    auto source = std::dynamic_pointer_cast<ResourceNode>(system_graph[b::source(e, system_graph)]);
    auto target = std::dynamic_pointer_cast<ResourceNode>(system_graph[b::target(e, system_graph)]);
    std::string name =
        std::format("interconnects.{}.{}<{}>{}", edge->reportCategory(), source->name(true), edge->name(), target->name(true));
    assert(!this->interconnect_edges_.contains(name));

    this->interconnect_edges_.emplace(name, EdgeSourceTarget{edge, source, target});
    this->active_cycles_.emplace(name, std::set<Interval>());
  }
}

void PerformanceLogger::populate_active_cycles_for_resources(bool concat_active_time) {
  // Record execution windows for stateful resources, optionally coalescing intervals.
  auto job_graph = this->graph_->graph();
  for (auto v : b::make_iterator_range(b::vertices(job_graph))) {
    auto job = std::dynamic_pointer_cast<Job>(job_graph[v]);
    if (job != nullptr) {
      auto stateful_resource = std::dynamic_pointer_cast<Op>(job->resource());
      if (stateful_resource != nullptr) {
        if (concat_active_time)
          insert_active_cycles(job->time(), stateful_resource->getResourceName());
        else
          this->active_cycles_[stateful_resource->getResourceName()].insert({job->startTime(), job->endTime()});
      }
    }
  }
}

void PerformanceLogger::populate_active_cycles_for_transfers(bool concat_active_time) {
  // Record execution windows for transfers, optionally coalescing intervals.
  auto job_graph = this->graph_->graph();
  for (auto v : b::make_iterator_range(b::vertices(job_graph))) {
    auto transfer_job = std::dynamic_pointer_cast<TransferJob>(job_graph[v]);
    if (transfer_job != nullptr) {
      for (std::shared_ptr<InterconnectEdge> edge : transfer_job->interconnectResources()) {
        std::string name = std::format("interconnects.{}.{}<{}>{}", edge->reportCategory(), edge->prev_resource()->name(true), edge->name(),
                                       edge->next_resource()->name(true));
        if (concat_active_time)
          insert_active_cycles(transfer_job->time(), name);
        else
          this->active_cycles_.at(name).insert({transfer_job->startTime(), transfer_job->endTime()});
      }
    }
  }
}

void PerformanceLogger::insert_active_cycles(Interval interval, const std::string& identifier) {
  // Merge overlapping/adjacent intervals to keep a canonical set of active cycles.
  assert(interval.end() >= interval.start());
  if (interval.start() < 0 || interval.end() < 0) {
    return;
  }
  // Rebuild active_cycles from active_cycles_ and new interval
  std::set<Interval> active_cycles;
  for (const Interval& range : this->active_cycles_[identifier]) {
    if (range.lt(interval)) {
      active_cycles.insert(range);
    } else if (range.gt(interval)) {
      active_cycles.insert(interval);
      interval = range;
    } else {
      // Extend the current interval so it subsumes overlaps encountered in order.
      interval.start(std::min(interval.start(), range.start()));
      interval.end(std::max(interval.end(), range.end()));
    }
  }
  active_cycles.insert(interval);
  this->active_cycles_.at(identifier) = active_cycles;
}

void PerformanceLogger::populate_resource_yaml(YAML::Node root, std::shared_ptr<Op> resource) {
  // Serialize a stateful resource into a nested YAML hierarchy using its resource path.
  std::vector<std::string> split_path;
  b::split(split_path, resource->getResourceName(), b::is_any_of("."));
  YAML::Node resource_node = recurse_path(root, split_path);
  resource_node["static_energy"] = resource->staticEnergy();
  resource_node["dynamic_energy"] = resource->dynamicEnergy();
  resource_node["area"] = resource->area();
  resource_node["gatable"] = resource->gatable();
  resource_node["active_cycles"] = make_active_cycles_node(this->active_cycles_.at(resource->getResourceName()));
}

void PerformanceLogger::populate_transfer_yaml(YAML::Node root, EdgeSourceTarget& edge_struct) {
  // Serialize an interconnect into a nested YAML hierarchy using its source name, its name, and its target name.
  auto [edge, source, target] = edge_struct;
  std::string name = std::format("interconnects.{}.{}<{}>{}", edge->reportCategory(), source->name(true), edge->name(), target->name(true));
  std::vector<std::string> split_path;
  b::split(split_path, name, b::is_any_of("."));
  YAML::Node resource_node = recurse_path(root, split_path);
  resource_node["static_energy"] = edge->staticEnergy();
  resource_node["dynamic_energy"] = edge->dynamicEnergy();
  // To be added
  // resource_node["area"] = edge->area();
  resource_node["gatable"] = edge->gatable();
  resource_node["active_cycles"] = make_active_cycles_node(this->active_cycles_.at(name));
}
