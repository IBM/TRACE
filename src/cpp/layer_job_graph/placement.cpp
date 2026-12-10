/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "placement.h"
#include <algorithm>
#include <boost/graph/breadth_first_search.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>
#include <boost/range/iterator_range.hpp>
#include <boost/utility/string_ref.hpp>
#include <numeric>
#include <optional>
#include <queue>
#include <tuple>
#include "../jobs/job.h"
#include "../layers/layer.h"
#include "../system/edge.h"
#include "../system/implementor.h"
#include "../system/op.h"
#include "../utils/errors.h"
#include "edge.h"
#include "layer_job_graph.h"
namespace b = boost;

SystemVertex get_vertex_by_path(const std::string& path, const ResourceExtendedSubGraph::GraphType& system_graph) {
  for (const auto& v : b::make_iterator_range(b::vertices(system_graph))) {
    auto resource = std::dynamic_pointer_cast<ResourceNode>(system_graph[v]);
    if (resource && resource->getResourcePath() == path) {
      return v;
    }
  }
  throw errors::Graph("Vertex not found for resource path: " + path);
}

std::vector<SystemVertex> get_min_hop_path(SystemVertex source, SystemVertex target, const ResourceExtendedSubGraph::GraphType& g) {
  std::vector<SystemVertex> path;
  std::vector<SystemVertex> predecessors(b::num_vertices(g), source);
  // BFS Visitor to find shortest path
  struct min_hop_bfs_visitor : public b::default_bfs_visitor {
    std::vector<SystemVertex>& predecessors_;
    SystemVertex goal_;
    bool& target_acquired_;
    min_hop_bfs_visitor(std::vector<SystemVertex>& predecessors, SystemVertex goal, bool& target_acquired)
        : predecessors_(predecessors), goal_(goal), target_acquired_(target_acquired) {}

    void tree_edge(SystemEdge e, const ResourceExtendedSubGraph::GraphType& g) const {
      if (target_acquired_)
        return;
      SystemVertex u = b::source(e, g);
      SystemVertex v = b::target(e, g);
      predecessors_[v] = u;
      if (v == goal_)
        target_acquired_ = true;
    }
  };
  if (source == target)
    return std::vector<SystemVertex>{source};
  bool target_acquired = false;
  min_hop_bfs_visitor vis(predecessors, target, target_acquired);
  predecessors[source] = source;

  b::breadth_first_search(g, source, b::visitor(vis));

  if (!target_acquired) {
    throw errors::Runtime(std::format("Path could not be found between vertex {} and {} in System", source, target));
  }

  for (SystemVertex v = target; v != source; v = predecessors[v]) {
    auto node = g[v];
    path.push_back(v);
  }
  path.push_back(source);

  std::ranges::reverse(path);
  return path;
}

std::pair<std::vector<std::shared_ptr<InterconnectEdge>>, std::vector<std::shared_ptr<ResourceNode>>> get_resources_by_path(
    std::vector<SystemVertex>& path, const ResourceExtendedSubGraph::GraphType& g) {
  std::vector<std::shared_ptr<InterconnectEdge>> interconnects;
  std::vector<std::shared_ptr<ResourceNode>> resource_nodes;
  std::shared_ptr<ResourceNode> next_resource;
  for (int i = 0; i < path.size() - 1; i++) {
    auto [edge, edge_exists] = b::edge(path[i], path[i + 1], g);
    auto interconnect = std::dynamic_pointer_cast<InterconnectEdge>(g[edge]);
    auto prev_resource = std::dynamic_pointer_cast<ResourceNode>(g[path[i]]);
    next_resource = std::dynamic_pointer_cast<ResourceNode>(g[path[i + 1]]);
    interconnect->prev_resource(prev_resource);
    interconnect->next_resource(next_resource);
    interconnects.push_back(interconnect);
    resource_nodes.push_back(prev_resource);
  }
  resource_nodes.push_back(next_resource);
  return {std::move(interconnects), std::move(resource_nodes)};
}

void findAllShortestPaths(SystemVertex source, const ResourceExtendedSubGraph::GraphType& g, std::vector<unsigned int>& distance) {
  const unsigned int INF = std::numeric_limits<unsigned int>::max();

  auto id = get(b::vertex_index, g);
  auto dist_pm = b::make_iterator_property_map(distance.begin(), id);

  dist_pm[source] = 0;
  b::breadth_first_search(g, source, b::visitor(b::make_bfs_visitor(b::record_distances(dist_pm, b::on_tree_edge{}))));
}

void ResourceManager::init(const std::shared_ptr<System>& system) {
  /// TODO: Consider a function that returns the underlying graph type directly.
  auto g = system->graph()->graph();
  auto n = b::num_vertices(g);
  ops.clear();
  op_resources.clear();
  used_immutable_resources.clear();
  ops.resize(n);
  resource_distances.resize(n);
  for (auto vertex : b::make_iterator_range(b::vertices(g))) {
    resource_distances[vertex].resize(n);
    findAllShortestPaths(vertex, g, resource_distances[vertex]);

    auto const& vertex_ops = g[vertex]->ops();
    for (auto op : vertex_ops) {
      ops[vertex].emplace(op->name(), op);
      op_resources[op->name()].push_back({vertex, false});
    }
  }
}

SystemVertex ResourceManager::allocateResource(std::string const& op, SystemVertex ref_vertex,
                                               const std::unordered_set<SystemVertex>& excluded) {
  auto it = op_resources.find(op);
  if (it == op_resources.end() || it->second.empty()) {
    spdlog::warn("No resource found for requested op {}", op);
    return -1;
  }

  auto& options = it->second;
  auto minVertex = options.end();
  for (auto resource = options.begin(); resource != options.end(); resource++) {
    if (excluded.contains(resource->vertex))
      continue;
    /// TODO: We need to do something with the assigned-ness of a resource
    if (minVertex == options.end() ||
        (ref_vertex != -1 && resource_distances[ref_vertex][resource->vertex] < resource_distances[ref_vertex][minVertex->vertex]))
      minVertex = resource;
  }
  if (minVertex == options.end()) {
    spdlog::warn("All resources for requested op {} are excluded", op);
    return -1;
  }

  auto assignedVertex = minVertex->vertex;
  // Remove resource from list of resource options
  options.erase(minVertex);

  if (ops[assignedVertex].at(op)->stationary())
    used_immutable_resources.insert(assignedVertex);
  else
    // Add the resource back to the list of options, but indicate its been assigned. This removal and re-adding seems stupid
    options.push_back({assignedVertex, true});

  return assignedVertex;
}

std::shared_ptr<Op> ResourceManager::getOp(SystemVertex v, std::string const& opName) {
  if (v == -1)
    return nullptr;

  auto it = ops[v].find(opName);
  if (it != ops[v].end())
    return it->second;
  else
    return nullptr;
}

std::string take_mapping_decision(const std::vector<std::shared_ptr<Implementor>>& possible_implementors, MappingPreference pref) {
  assert(!possible_implementors.empty());

  if (possible_implementors.size() == 1 || pref == MappingPreference::Any)
    return possible_implementors[0]->name();

  bool prefer_analog = pref == MappingPreference::Analog;
  for (auto& impl : possible_implementors) {
    bool is_analog = impl->tags().contains("analog");  // todo add boolean to op description
    if (prefer_analog == is_analog) {
      return impl->name();
    }
  }
  // no impl matched our preference
  return possible_implementors[0]->name();
}

void LayerJobGraph::map_jobs(const std::string& output_filename, MappingPreference mapping_pref) {
  std::ofstream file_out(output_filename);
  if (!file_out.is_open())
    throw errors::IO(std::format("Failed to open file for writing: {}", output_filename));

  const auto systemOps = system_->ops();
  const auto implementations = system_->implementations();

  // Iterate over the vertices in the graph
  for (const auto& v : b::make_iterator_range(b::vertices(graph_))) {
    auto layer = std::dynamic_pointer_cast<VirtualNode>(graph_[v]);
    if (layer->opName().empty())
      throw errors::Runtime("In what situation does a node not have an op_name?");
    std::string op_name = layer->opName();

    std::string implementor_name;
    // Search for the corresponding resource name in the system implementations
    for (const auto& [impl_key, kernels] : implementations) {
      if (std::ranges::find(kernels, op_name) != kernels.end()) {
        implementor_name = impl_key;
        break;
      }
    }
    if (implementor_name.empty()) {
      inform_once(spdlevel::warn, "Skipping vertices with kernel {} as the system cannot implement this kernel", op_name);
      continue;
    }

    // Replace the op name with its implementor in the list. Ops that don't
    // have a corresponding resource name are removed from the list.
    std::vector<std::shared_ptr<Implementor>> possible_implementors;
    for (const auto& [op_key, implementor] : systemOps) {
      if (implementor_name == implementor->implements()) {
        possible_implementors.push_back(implementor);
      }
    }

    if (possible_implementors.empty() && layer->mapping() == "") {
      inform_once(spdlevel::warn, "Skipping vertices with kernel {} as the system cannot implement this kernel", op_name);
      continue;
    }
    std::string mapped_op = layer->mapping();
    if (mapped_op != "") {
      if (mapped_op == "dont_map") {
        spdlog::trace("job {} w/op type {}: mapping already specified as dont_map; skipping auto mapping", layer->id(), layer->opName());
        continue;
      } else if (!std::ranges::any_of(possible_implementors, [&](const auto& obj) { return obj->name() == mapped_op; })) {
        throw errors::Key(std::format("job {} w/op type {}: Specified mapping {} not found in possible implementors", layer->id(),
                                      layer->opName(), mapped_op));
      }
      spdlog::trace("job {} w/op type {}: mapping already specified at {}; skipping auto mapping", layer->id(), layer->opName(), mapped_op);
    } else {
      // If several resources were found, use preference to break tie.
      mapped_op = take_mapping_decision(possible_implementors, mapping_pref);
    }

    // If a resource names were found, update mapped_op and name
    // Write the mapping to the output file
    file_out << layer->id() << ":\n";
    file_out << "  mapped_op: " << mapped_op;
    if (possible_implementors.size() > 1) {
      // Add a comment with different options.
      file_out << " # [";
      for (const auto& option : possible_implementors)
        file_out << option->name() << ", ";
      file_out << "]";
    }
    file_out << "\n";
    file_out << "  name: " << op_name << "\n";
  }
  file_out.close();  // Close the file
  spdlog::debug("Job-resource mappings written to {}", output_filename);
}

bool check_for_matching_io(const std::shared_ptr<Job>& job, const std::shared_ptr<Op>& resource, const BaseLayerJobGraphType& job_graph) {
  bool found_io = false;
  std::shared_ptr<VirtualNode> slice_node = nullptr;
  std::shared_ptr<GlobalIOLayer> io_node;
  for (auto edge : b::make_iterator_range(b::in_edges(job->id(), job_graph))) {
    auto input_node = std::dynamic_pointer_cast<VirtualNode>(job_graph[b::source(edge, job_graph)]);
    if (std::static_pointer_cast<Dependency>(job_graph[edge])->argumentTag() != "mat2")
      continue;
    if (input_node->opName() == "aten::slice.Tensor") {
      LayerJobGraph::EdgeDescriptor e = *b::in_edges(input_node->id(), job_graph).first;
      slice_node = input_node;
      input_node = std::dynamic_pointer_cast<VirtualNode>(job_graph[b::source(e, job_graph)]);
    }
    io_node = std::dynamic_pointer_cast<GlobalIOLayer>(input_node);
    if (io_node != nullptr) {
      found_io = true;
      break;
    }
  }
  // For now, don't allow jobs that don't have an immediate IO to be mapped to a stationary resource
  // (when would we want something different?)
  if (!found_io)
    return false;
  for (auto edge : b::make_iterator_range(b::out_edges(io_node->id(), job_graph))) {
    auto output_node = std::dynamic_pointer_cast<VirtualNode>(job_graph[b::target(edge, job_graph)]);
    if (output_node->opName() == "aten::slice.Tensor") {
      if (slice_node != output_node)
        continue;
      LayerJobGraph::EdgeDescriptor e = *b::out_edges(output_node->id(), job_graph).first;
      output_node = std::dynamic_pointer_cast<Job>(job_graph[b::target(e, job_graph)]);
    }
    if (auto job_node = std::dynamic_pointer_cast<Job>(output_node); job_node && job_node != job && job_node->resource() == resource) {
      return true;
    }
  }
  return false;
}

/**
 * @brief Groups the vertices that are connected by SYNCHRONOUS scheduling edges.
 *
 * The jobs of one group start at the same time, so they must run on distinct resources.
 */
struct SynchronousGroups {
  std::vector<LayerJobGraph::VertexDescriptor> group;  ///< For every vertex, the representative vertex of its group
  std::vector<int> position;                           ///< For every vertex, its position along the synchronous edges of its group
  std::vector<int> size;                               ///< For every vertex, the number of vertices in its group
};

SynchronousGroups find_synchronous_groups(const BaseLayerJobGraphType& g) {
  using Vertex = LayerJobGraph::VertexDescriptor;
  auto is_synchronous = [&g](auto e) {
    return std::static_pointer_cast<Dependency>(g[e])->schedulingDependencyType() == SchedulingDependencyType::SYNCHRONOUS;
  };
  SynchronousGroups groups{std::vector<Vertex>(b::num_vertices(g)), std::vector<int>(b::num_vertices(g), 0),
                           std::vector<int>(b::num_vertices(g), 0)};
  std::iota(groups.group.begin(), groups.group.end(), Vertex{0});
  auto find = [&groups](Vertex v) {
    while (groups.group[v] != v) {
      groups.group[v] = groups.group[groups.group[v]];
      v = groups.group[v];
    }
    return v;
  };
  for (auto e : b::make_iterator_range(b::edges(g)))
    if (is_synchronous(e))
      groups.group[find(b::source(e, g))] = find(b::target(e, g));
  std::vector<int> group_sizes(b::num_vertices(g), 0);
  for (Vertex v : b::make_iterator_range(b::vertices(g))) {
    groups.group[v] = find(v);
    group_sizes[groups.group[v]]++;
  }
  for (Vertex v : b::make_iterator_range(b::vertices(g)))
    groups.size[v] = group_sizes[groups.group[v]];

  // The synchronous edges form a DAG: relax the positions from the group roots outwards
  std::queue<Vertex> pending;
  for (Vertex v : b::make_iterator_range(b::vertices(g)))
    if (std::ranges::none_of(b::make_iterator_range(b::in_edges(v, g)), is_synchronous))
      pending.push(v);
  while (!pending.empty()) {
    Vertex v = pending.front();
    pending.pop();
    for (auto e : b::make_iterator_range(b::out_edges(v, g))) {
      Vertex target = b::target(e, g);
      if (is_synchronous(e) && groups.position[target] < groups.position[v] + 1) {
        groups.position[target] = groups.position[v] + 1;
        pending.push(target);
      }
    }
  }
  return groups;
}

void LayerJobGraph::place_jobs(const std::string& yaml_filename) {
  spdlog::debug("START placement");
  // {node, last_nearest_resource}
  std::map<Vertex, SystemVertex> v_resource_map;
  // Jobs of one synchronous group start together, so they need distinct resources.
  const auto sync_groups = find_synchronous_groups(graph_);
  std::map<std::pair<Vertex, std::string>, std::unordered_set<SystemVertex>> group_resources;
  // The weight slices of a synchronous group (e.g. the column slices of a wide matmul) that stem from the same node before the
  // batch split run the same weights, which live on one resource.
  // Keyed by the original node, the mapping and the position within the synchronous group.
  using WeightKey = std::tuple<int, std::string, int>;
  std::map<WeightKey, SystemVertex> weight_resources;

  for (Vertex v : vertex_range())
    if (b::in_degree(v, graph_) == 0)
      v_resource_map[v] = -1;

  while (!v_resource_map.empty()) {
    auto [v, last_nearest_resource] = *(v_resource_map.begin());

    Vertex nearest_resource = last_nearest_resource;
    if (auto job = std::dynamic_pointer_cast<Job>(graph_[v])) {
      if (job->resource() != nullptr) {
        spdlog::trace("job {} w/mapping {}: already placed at resource {} ({}); skipping auto placement", job->id(), job->mapping(),
                      job->resource()->getResourcePath(), job->resource()->getResourceName());
        nearest_resource = job->resource()->parent()->id();
        group_resources[{sync_groups.group[v], job->mapping()}].insert(nearest_resource);
      } else {
        auto mapping = job->mapping();
        auto& group_resource_set = group_resources[{sync_groups.group[v], mapping}];
        std::optional<WeightKey> weight_key;
        if (sync_groups.size[v] > 1 && job->containsInputArgument("original_id")) {
          weight_key = {py::cast<int>(job->inputArgument("original_id", true).constantValue()), mapping, sync_groups.position[v]};
        }
        if (weight_key && weight_resources.contains(*weight_key)) {
          nearest_resource = weight_resources.at(*weight_key);
        } else {
          nearest_resource = ResourceManager::getInstance().allocateResource(mapping, last_nearest_resource, group_resource_set);
          if (weight_key && nearest_resource != -1)
            weight_resources[*weight_key] = nearest_resource;
        }
        if (nearest_resource != -1)
          group_resource_set.insert(nearest_resource);
        auto op = ResourceManager::getInstance().getOp(nearest_resource, mapping);
        if (op) {
          job->set_resource(op);
          spdlog::trace("job {} w/mapping {}: placed at resource {} ({})", job->id(), job->mapping(), job->resource()->getResourcePath(),
                        job->resource()->getResourceName());
        } else {
          spdlog::warn("job {} w/mapping {}: No suitable resource found", job->id(), job->mapping());
        }
      }
    }

    for (auto edge : b::make_iterator_range(b::out_edges(v, graph_))) {
      Vertex child = b::target(edge, graph_);
      if (!v_resource_map.contains(child) || v_resource_map[child] == -1)
        v_resource_map[child] = nearest_resource;
    }
    v_resource_map.erase(v);
  }
  spdlog::debug("END placement");
  this->generate_placement_yaml(yaml_filename);
}

void LayerJobGraph::generate_placement_yaml(const std::string& filename) const {
  std::ostringstream out;
  spdlog::debug("Updated placement writing");
  int v_id = 0;
  for (Vertex v : vertex_range()) {
    if (auto job = std::dynamic_pointer_cast<Job>(graph_[v]); job) {
      out << v_id << ":\n";
      out << "  mapped_op: " << job->opName() << "\n";
      out << "  mapping: " << job->mapping() << "\n";
      out << "  resource: " << ((job->resource() == nullptr) ? "none" : job->resource()->getResourcePath()) << "\n";
    }
    v_id++;
  }

  std::ofstream fout(filename);
  fout << out.str();
}

void LayerJobGraph::set_placement(const std::string& filename) const {
  std::ifstream fin(filename);
  if (!fin)
    throw errors::IO("Failed to open file: " + filename);

  std::string line;
  std::unordered_map<int64_t, std::string> job_to_mapped_op;
  std::unordered_map<int64_t, std::string> job_to_mapping;
  std::unordered_map<int64_t, std::string> job_to_resource;

  while (std::getline(fin, line)) {
    std::istringstream iss(line);
    int64_t job_id;
    char colon;
    std::string key;
    std::string value;

    iss >> job_id >> colon;
    if (iss) {
      std::getline(fin, line);
      std::istringstream mapped_op_iss(line);
      mapped_op_iss >> key >> value;
      if (key == "mapped_op:") {
        job_to_mapped_op[job_id] = value;
      }

      std::getline(fin, line);
      std::istringstream name_iss(line);
      name_iss >> key >> value;
      if (key == "mapping:") {
        job_to_mapping[job_id] = value;
      }

      std::getline(fin, line);
      std::istringstream resource_iss(line);
      resource_iss >> key >> value;
      if (key == "resource:") {
        job_to_resource[job_id] = value;
      }
    }
  }
  for (Vertex v : vertex_range()) {
    if (auto job = std::dynamic_pointer_cast<Job>(graph_[v]); job && job_to_mapping.contains(v) && job_to_resource.contains(v)) {
      const std::string& resource_name = job_to_resource[v];

      std::shared_ptr<const ResourceNode> resource = system_->getResource(resource_name);

      if (resource) {
        job->set_resource(std::const_pointer_cast<ResourceNode>(resource));
        spdlog::trace("Setting job {} resource: {}", v, resource_name);
      } else {
        spdlog::warn("No resource found with name: {}", resource_name);
      }
    }
  }
}

void LayerJobGraph::set_routing(const std::string& filename) const {
  std::ifstream file(filename);
  if (!file)
    throw errors::IO("Failed to open file: " + filename);

  std::string line;
  std::unordered_map<int64_t, std::vector<std::string>> job_to_edges;
  int currentKey = -1;

  // reading routing.yaml
  while (std::getline(file, line)) {
    if (line.empty()) {
      continue;
    }
    if (line.find(':') != std::string::npos && line.back() == ':') {
      std::string keyStr = line.substr(0, line.length() - 1);
      currentKey = std::stoi(keyStr);
      job_to_edges[currentKey] = std::vector<std::string>();
    } else if (line.length() > 2 && line.substr(0, 2) == "- " && currentKey != -1) {
      std::string value = line.substr(2);
      job_to_edges[currentKey].push_back(value);
    }
  }
  file.close();

  // obtaining the interconnect edge objects from identifier strings, and assigning them to the transfer jobs
  for (auto& [job_id, edges] : job_to_edges) {
    std::vector<std::shared_ptr<InterconnectEdge>> edge_objects;
    for (auto& edge : edges) {
      edge_objects.push_back(system_->getInterconnectEdge(edge));
    }
    auto job = std::dynamic_pointer_cast<TransferJob>(graph_[job_id]);
    job->interconnectResources(edge_objects);
  }

  return;
}
