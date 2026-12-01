/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "layer_job_graph.h"
#include <ATen/ATen.h>
#include <ghl/cereal/cereal.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <boost/format.hpp>
#include <boost/graph/topological_sort.hpp>
#include <magic_enum/magic_enum.hpp>
#include <memory>
#include <typeinfo>
#include "../jobs/job.h"
#include "../layers/layer.h"
#include "../system/resource_node.h"
#include "../system/system.h"
#include "edge.h"

namespace b = boost;

template <typename T>
std::string v_to_str(const std::vector<T>& vec) {
  std::stringstream result;
  std::ranges::copy(vec, std::ostream_iterator<T>(result, " "));
  return result.str();
}

std::string v_to_str(const TensorSizes& vec_of_vecs) {
  std::stringstream ss;
  bool first_tensor = true;
  for (const TensorSize& vec : vec_of_vecs) {
    if (!first_tensor)
      ss << " ";
    first_tensor = false;
    bool first_dim = true;
    for (SymDim v : vec) {
      if (!first_dim)
        ss << "x";
      first_dim = false;
      ss << v;
    }
  }
  return ss.str();
}

std::string path_to_str(const std::vector<Coordinate2D>& path) {
  std::stringstream ss;
  ss << "   ";
  for (const Coordinate2D& path_step : path)
    ss << std::string(path_step) << " - ";
  std::string ret = ss.str();
  return ret.substr(0, ret.size() - 3);
}

std::string map_to_str(const std::map<std::string, int>& m) {
  std::stringstream ss;
  bool first = true;

  for (const auto& pair : m) {
    if (!first) {
      ss << ", ";
    }
    ss << pair.first << ": " << pair.second;
    first = false;
  }

  return ss.str();
}

void LayerJobGraph::merge(LayerJobGraph const& g, unsigned int subgraph_count) {
  std::vector<Vertex> map(b::num_vertices(g.graph()));
  for (auto vertex : g.vertex_range()) {
    auto new_vertex = add_vertex();
    graph_[new_vertex] = g[vertex]->clone();

    // Remap io nodes so we can correctly check and execute multi tenant subgraphs simultaneously
    if (auto io_node = std::dynamic_pointer_cast<GlobalIOLayer>(graph_[new_vertex]))
      io_node->mapping(std::to_string(subgraph_count) + "#" + io_node->mapping());

    map[vertex] = new_vertex;
  }

  for (auto edge : g.edge_range()) {
    auto src = g.edge_source(edge);
    auto tgt = g.edge_target(edge);

    auto new_edge = add_edge(map[src], map[tgt]);
    graph_[new_edge] = g[edge];
  }
}

template <class T>
std::string LayerJobGraph::write_property(const std::string& name, T value, bool newline) const {
  std::string res = b::str(b::format("<B>%s:</B> %s") % name % value);
  if (newline) {
    res.append("<br/>");
  }
  return res;
}

std::string LayerJobGraph::write_input_arguments(const argumentMap& arguments) const {
  std::string res = "";
  for (const auto& [name, argument] : arguments) {
    if (!argument.constantValue().is(py::none())) {
      if (argument.type() == "Tensor" || argument.type() == "Optional[Tensor]") {
        auto tensor = py::cast<at::Tensor>(argument.constantValue());
        res.append(write_property(name, tensor.sizes()));
      } else {
        res.append(write_property(name, argument.constantValue()));
      }
    }
  }
  return res;
}

std::string LayerJobGraph::write_vertex_id(Vertex id, bool close_property_tag) const {
  std::string res = write_property("vertex_id", id, false);
  if (close_property_tag) {
    res.append(">]");
  }
  return res;
}

void LayerJobGraph::vertex_property_writer(std::ostream& out, const Vertex& v) const {
  if (auto job = std::dynamic_pointer_cast<Job>(graph()[v])) {
    auto transfer_job = std::dynamic_pointer_cast<TransferJob>(graph()[v]);

    std::string res = "[shape=rectangle, style=filled, ";
    if (transfer_job) {
      res.append("fillcolor=lightyellow2, ");
    } else {
      res.append("fillcolor=cadetblue1, ");
    }
    res.append("label=<[job] ");
    res.append(write_property("id", job->id()));
    res.append(write_property("mapping", job->mapping()));
    res.append(write_property("op_name", job->opName()));
    res.append(write_property("width", job->width()));
    res.append(write_property("start_time", job->startTime()));
    res.append(write_property("end_time", job->endTime()));
    res.append(write_property("resource", (job->resource()) ? job->resource()->getResourceName() : "none"));
    res.append(write_input_arguments(job->inputArguments()));
    res.append(write_property("tensor_sizes", v_to_str(job->tensorSizes())));
    res.append(write_property("dynamic_dims", v_to_str(job->dynamicDims())));
    if (transfer_job) {
      res.append(write_property("source", transfer_job->resourceSrc()->getResourceName()));
      res.append(write_property("sink", transfer_job->resourceSink()->getResourceName()));
      auto src_node = transfer_job->resourceSrc()->parent()->getResourceName();
      if (auto sink_node = transfer_job->resourceSink()->parent()->getResourceName(); src_node != sink_node) {
        res.append(write_property("inter_node_transfer", "true"));
        res.append(write_property("source_node", src_node));
        res.append(write_property("sink_node", sink_node));
      } else
        res.append(write_property("inter_node_transfer", "false"));
      auto resource = std::dynamic_pointer_cast<StatefulResourceNode>(transfer_job->resource());
    }

    res.append(write_vertex_id(v));
    out << res;
    return;
  }

  if (auto global_IO = std::dynamic_pointer_cast<GlobalIOLayer>(graph()[v]); global_IO != nullptr) {
    std::string direction = "IN";
    if (!global_IO->isInput()) {
      direction = "OUT";
    }
    std::string res = "[shape=oval, label=<[IO] ";
    res.append(write_property("id", global_IO->id()));
    res.append(write_property("name", global_IO->mapping()));
    res.append(write_property("start_time", global_IO->startTime()));
    res.append(write_property("end_time", global_IO->endTime()));
    res.append(write_property("tensor_sizes", v_to_str(global_IO->tensorSizes())));
    res.append(write_property("dynamic_dims", v_to_str(global_IO->dynamicDims())));
    res.append(write_property("direction", direction));
    res.append(write_vertex_id(v));
    out << res;
    return;
  }

  auto layer = std::dynamic_pointer_cast<VirtualNode>(graph()[v]);
  if (layer != nullptr) {
    std::string res = "[shape=rectangle, label=<[virtual] ";
    res.append(write_property("id", layer->id()));
    res.append(write_property("op_name", layer->opName()));
    res.append(write_input_arguments(layer->inputArguments()));
    res.append(write_property("start_time", layer->startTime()));
    res.append(write_property("end_time", layer->endTime()));
    res.append(write_property("tensor_sizes", v_to_str(layer->tensorSizes())));
    res.append(write_property("dynamic_dims", v_to_str(layer->dynamicDims())));
    res.append(write_vertex_id(v));
    out << res;
  } else {
    out << std::format("[shape=rectangle, label=<<B>UNKNOWN</B>>]");
  }
}

void LayerJobGraph::edge_property_writer(std::ostream& out, const Edge& edge) const {
  auto dependency = std::dynamic_pointer_cast<Dependency>(graph()[edge]);
  if (!dependency)
    return;
  switch (dependency->schedulingDependencyType()) {
    case SchedulingDependencyType::ATOMIC:
      out << std::format("[label=<{}>,color=\"blue\"]", dependency->argumentTag());
      break;
    case SchedulingDependencyType::SYNCHRONOUS:
      out << std::format("[label=<{}>,color=\"green\"]", dependency->argumentTag());
      break;
    case SchedulingDependencyType::UNSPECIFIED:
      out << std::format("[label=<{}>]", dependency->argumentTag());
      break;
  }
  return;
}

/**
 * @brief Sorts the graph topologically, giving precedence
 * to nodes on the longest path between an input and an output.
 * If there is a tie, maintain "momentum" by choosing the child of the
 * last numbered node.
 *
 **/
void LayerJobGraph::topological_sort_longest_path() {
  // Compute longest distance to the output H (critical path height h(v)).
  std::vector<Vertex> topo;
  b::topological_sort(graph_, std::back_inserter(topo));
  std::vector<int> height(b::num_vertices(graph_), 0);
  for (Vertex v : topo) {
    int max_child = -1;
    for (auto e : b::make_iterator_range(b::out_edges(v, graph_))) {
      auto tgt = b::target(e, graph_);
      max_child = std::max(max_child, height[tgt]);
    }
    height[v] = max_child < 0 ? 0 : 1 + max_child;
  }

  // Topological order biased by critical-path height. When there is a tie on
  // height, prefer staying on the current chain (i.e. choose a child of the
  // last emitted vertex).
  std::vector<std::size_t> indeg(b::num_vertices(graph_), 0);
  for (auto v : b::make_iterator_range(b::vertices(graph_)))
    indeg[v] = b::in_degree(v, graph_);

  std::vector<Vertex> ready;
  for (auto v : b::make_iterator_range(b::vertices(graph_)))
    if (indeg[v] == 0)
      ready.push_back(v);

  std::vector<Vertex> ordering;
  std::optional<Vertex> last_emitted;
  auto is_child_of_last = [&](Vertex v) {
    return last_emitted && b::edge(*last_emitted, v, graph_).second;
  };

  while (!ready.empty()) {
    auto best_it = ready.begin();
    for (auto it = ready.begin(); it != ready.end(); ++it) {
      bool best_child = is_child_of_last(*best_it);
      bool cand_child = is_child_of_last(*it);
      if (cand_child != best_child) {
        if (cand_child)
          best_it = it;
        continue;
      }
      if (height[*it] > height[*best_it])
        best_it = it;
      // else: tie — keep current best_it
    }

    Vertex v = *best_it;
    ready.erase(best_it);
    ordering.push_back(v);
    last_emitted = v;
    for (auto e : b::make_iterator_range(b::out_edges(v, graph_))) {
      auto tgt = b::target(e, graph_);
      if (--indeg[tgt] == 0)
        ready.push_back(tgt);
    }
  }
  BaseLayerJobGraphType new_graph;
  std::map<Vertex, Vertex> mapping;
  for (Vertex v : ordering) {
    mapping[v] = b::add_vertex(graph_[v], new_graph);
    new_graph[mapping[v]]->id(mapping[v]);
  }
  for (Vertex u : b::make_iterator_range(b::vertices(graph_))) {
    for (Edge e : b::make_iterator_range(b::out_edges(u, graph_))) {
      Vertex src = mapping.at(b::source(e, graph_));
      Vertex trg = mapping.at(b::target(e, graph_));
      b::add_edge(src, trg, graph_[e], new_graph);
    }
  }
  graph_ = new_graph;
  return;
}

void LayerJobGraph::save_graph(const std::string& path, archive_type type) {
  std::ofstream os(path, std::ios::binary);
  if (type == archive_type::JSON) {
    cereal::JSONOutputArchive oar(os);
    // oar(cereal::make_nvp("system", this->system_));
    oar(cereal::make_nvp("graph", this->graph_));
  } else {
    throw errors::IO(std::format("Unsupported archive type {} specified.", std::string(magic_enum::enum_name(type))));
  }
}

void LayerJobGraph::load_graph(const std::string& path, archive_type type) {
  std::ifstream is(path, std::ios::binary);
  if (type == archive_type::JSON) {
    cereal::JSONInputArchive iar(is);
    // iar(cereal::make_nvp("system", this->system_));
    iar(cereal::make_nvp("graph", this->graph_));
  } else {
    throw errors::IO(std::format("Unsupported archive type {} specified.", std::string(magic_enum::enum_name(type))));
  }
}
