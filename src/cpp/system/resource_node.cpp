/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "resource_node.h"
#include <algorithm>
#include <numeric>
#include "../jobs/job.h"
#include "../utils/errors.h"
#include "../utils/interval.h"
#include "../utils/latency_bindings.h"
#include "op.h"
#include "pybind11/pytypes.h"

std::shared_ptr<ResourceNode> ResourceNode::cloneResource() const {

  std::vector<std::shared_ptr<Op>> cloned_ops;
  cloned_ops.reserve(ops_.size());
  for (const auto& op : ops_) {
    cloned_ops.push_back(op->cloneResource(op->name()));
  }
  std::shared_ptr<ResourceNode> cloned = std::make_shared<ResourceNode>(*this, cloned_ops);
  for (const auto& p : cloned->vertices()) {
    auto sub_node = p.second;
    sub_node->parent(cloned);
  }
  for (const auto& op : cloned->ops()) {
    op->parent(cloned);
  }
  return cloned;
}

std::shared_ptr<Op> ResourceNode::checkOpSupported(const std::string& op_name) const {
  for (const auto& op : ops_) {
    if (op->name() == op_name) {
      return op;
    }
  }
  return nullptr;
}

void ResourceNode::build_graph(bool clone) const {
  // if no subresources, no graph then
  if (vertices_.empty()) {
    return;
  }

  // width of a graph is the measure of how much does it cover in the system graph coordinates
  std::map<Coordinate2D, std::pair<int, int>> width;
  std::map<int, int> width_x({{-1, 0}});
  std::map<int, int> width_y({{-1, 0}});
  std::pair<int, int> graph_shape(0, 0);

  std::map<Coordinate2D, ResourceExtendedSubGraph::GraphType*> added_subgraphs;

  for (auto& [coordinate, vertex] : vertices_) {
    int max_x = 0;
    int max_y = 0;
    // a subgraph is added to the graph for each subresource
    added_subgraphs[coordinate] = &graph_->add_subgraph(vertex->name() + "_" + std::to_string(vertex->id()));

    if (vertex->vertices().empty()) {  // vertex is atomic
      graph_->add_vertex(vertex, *added_subgraphs[coordinate]);
      width[coordinate] = std::make_pair<int, int>(max_x + 1, max_y + 1);
      graph_shape.first = std::max(graph_shape.first, coordinate.x() + 1);
      graph_shape.second = std::max(graph_shape.second, coordinate.y() + 1);
      continue;
    }

    // otherwise, vertex has a subgraph
    auto subgraph = vertex->graph();  // subgraph is taken from graph object in the vertex
    for (auto sub_vertex : b::make_iterator_range(b::vertices(subgraph->graph()))) {
      auto sub_node = subgraph->graph()[sub_vertex];
      Coordinate2D subgraph_coord = sub_node->coord();

      b::add_vertex(graph_->add_vertex(sub_node), *added_subgraphs[coordinate]);
      max_x = std::max(max_x, subgraph_coord.x());
      max_y = std::max(max_y, subgraph_coord.y());
    }
    for (auto edge : b::make_iterator_range(b::edges(subgraph->graph()))) {
      auto [e, r] = b::add_edge(b::source(edge, subgraph->graph()), b::target(edge, subgraph->graph()), *added_subgraphs[coordinate]);
      (*added_subgraphs[coordinate])[e] = subgraph->graph()[edge];
    }
    width[coordinate] = std::make_pair<int, int>(max_x + 1, max_y + 1);
    graph_shape.first = std::max(graph_shape.first, coordinate.x() + 1);
    graph_shape.second = std::max(graph_shape.second, coordinate.y() + 1);
  }

  if (!clone) {  // we should do this only in the first build, not in clones
    int cumulative_x_width = 0;
    for (int i = 0; i < graph_shape.first; ++i) {
      int x_width_for_column = 0;
      for (int j = 0; j < graph_shape.second; ++j) {
        x_width_for_column = std::max(x_width_for_column, width[Coordinate2D(i, j)].first);
      }
      cumulative_x_width += x_width_for_column;
      width_x[i] = cumulative_x_width;
    }

    int cumulative_y_width = 0;
    for (int j = 0; j < graph_shape.second; ++j) {
      int y_width_for_row = 0;
      for (int i = 0; i < graph_shape.first; ++i) {
        y_width_for_row = std::max(y_width_for_row, width[Coordinate2D(i, j)].second);
      }
      cumulative_y_width += y_width_for_row;
      width_y[j] = cumulative_y_width;
    }

    // assigning global coordinates to subgraph nodes
    for (auto [coord, subgraph_ptr] : added_subgraphs) {
      ResourceExtendedSubGraph::GraphType& subgraph = *subgraph_ptr;
      int start_x = width_x[coord.x() - 1];
      int start_y = width_y[coord.y() - 1];
      for (auto vertex : boost::make_iterator_range(b::vertices(subgraph))) {
        auto& node = subgraph[vertex];
        node->coord(Coordinate2D(start_x + node->coord().x(), start_y + node->coord().y()));
      }
    }
  }

  // now assign the edges connecting the subgraphs
  for (auto [src_trg, edge] : edges_) {
    auto [src_coord, trg_coord] = src_trg;
    auto global_src = added_subgraphs[src_coord]->local_to_global(edge->src());
    auto global_trg = added_subgraphs[trg_coord]->local_to_global(edge->trg());
    auto cloned_edge = edge->cloneResource(global_src, global_trg);
    if (edge->interconnectEdgeType() != InterconnectEdgeType::UNI) {
      auto cloned_reverse = edge->cloneResource(global_trg, global_src);
      if (edge->interconnectEdgeType() == InterconnectEdgeType::BI) {
        cloned_edge->reverse(cloned_reverse);
        cloned_reverse->reverse(cloned_edge);
      }
      graph_->graph()[b::add_edge(global_trg, global_src, graph_->graph()).first] = cloned_reverse;
    }
    graph_->graph()[b::add_edge(global_src, global_trg, graph_->graph()).first] = cloned_edge;
  }
  graph_->update_graph_attributes();
  return;
}

// Function checks if a given time falls under any of the occupancy intervals
// binary searching multisets is not possible, but it should still be optimizable
bool search_time_intervals(const std::multiset<Interval>& intervals, latency_t time) {
  for (const auto& interval : intervals) {
    if (time > interval.start() && time < interval.end())
      return true;
    if (interval.start() > time)
      break;
  }
  return false;
}

bool ResourceNode::is_occupied_at(latency_t time) const {
  return search_time_intervals(occupancy_intervals_, time);
}

// calculates sum by default, if a lambda function comes, it should execute it just as the one in edge.cpp
latency_t ResourceNode::accumulate_transfer_latency(const std::vector<latency_t>& latencies) const {
  if (latencies.empty())
    return 0;
  if (latency_lambda_ == "sum") {
    return std::accumulate(latencies.begin(), latencies.end(), latency_t(0));
  } else if (latency_lambda_ == "max") {
    return *(std::max_element(latencies.begin(), latencies.end()));
  }
  // define the lambda function by using latencies
  else {
    py::dict globals = py::globals();
    globals["latencies"] = py::cast(latencies, py::return_value_policy::reference);
    py::exec(latency_lambda_, globals);
    return globals["result"].cast<latency_t>();
  }
}

latency_t StatefulResourceNode::latency(const std::shared_ptr<const Job>& job) {
  if (latency_lambda_.empty())
    return base_latency_;
  else {
    if (job) {
      auto it = job_latencies_.find(job);
      if (it != job_latencies_.end())
        return it->second;
    }
    py::dict globals = py::globals();
    globals["job"] = py::cast(job, py::return_value_policy::reference);
    globals["resource"] = py::cast(this, py::return_value_policy::reference);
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
    globals["resource"] = py::none();
    globals["result"] = py::none();
    return result;
  }
}

Coordinate2D::operator std::string() const {
  return std::format("{},{}", x_, y_);
}

std::shared_ptr<const ResourceNode> ResourceNode::getResourceNode(const std::vector<std::string>& identifiers) const {
  if (identifiers.empty() || identifiers[0] != name_) {
    return nullptr;
  } else if (identifiers.size() == 2) {
    for (const auto& [coordinate, vertex] : vertices_) {
      if (vertex->name() == identifiers[1])
        return vertex;
    }
    for (const auto& op : ops_) {
      if (op->name() == identifiers[1])
        return op;
    }
    return nullptr;
  }

  for (const auto& [coordinate, vertex] : vertices_) {
    if (std::shared_ptr<const ResourceNode> found_resource =
            vertex->getResourceNode(std::vector<std::string>(identifiers.begin() + 1, identifiers.end()));
        found_resource != nullptr)
      return found_resource;
  }
  throw errors::Key(std::format("Did not find child {} in resource {}", identifiers[1], name_));
}

std::shared_ptr<ResourceNode> ResourceNode::getResourceNodeById(const std::vector<std::string>& identifiers) {
  if (identifiers.empty() || identifiers[0] != std::to_string(id())) {
    return nullptr;
  } else if (identifiers.size() == 2) {
    for (const auto& [coordinate, vertex] : vertices_) {
      if (std::to_string(vertex->id()) == identifiers[1])
        return vertex;
    }
    for (const auto& op : ops_) {
      if (std::to_string(op->id()) == identifiers[1])
        return op;
    }
    return nullptr;
  }

  for (const auto& [coordinate, vertex] : vertices_) {
    if (std::shared_ptr<ResourceNode> found_resource =
            vertex->getResourceNodeById(std::vector<std::string>(identifiers.begin() + 1, identifiers.end()));
        found_resource != nullptr)
      return found_resource;
  }
  throw errors::Key(std::format("Did not find child {} in resource {}", identifiers[1], std::to_string(id())));
}

std::string ResourceNode::getResourcePath() const {
  return (parent_ != nullptr) ? std::format("{}.{}", parent_->getResourcePath(), id()) : std::to_string(id());
}

std::string ResourceNode::getResourceName() const {
  return (parent_ != nullptr) ? std::format("{}.{}", parent_->getResourceName(), name(true)) : name(true);
}
