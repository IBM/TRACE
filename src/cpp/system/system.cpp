/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "system.h"
#include <queue>
namespace b = boost;

std::shared_ptr<ResourceNode> System::getResource(const std::string& identifier_list) {

  char delimiter = '.';
  std::vector<std::string> identifiers;
  b::split(identifiers, identifier_list, b::is_any_of(std::string(1, delimiter)));
  if (identifiers.empty())
    throw errors::Runtime("No arguments passed to system::getResource");
  if (std::shared_ptr<ResourceNode> found_resource = node_->getResourceNodeById(identifiers); found_resource != nullptr)
    return found_resource;
  throw errors::Key(std::format("Did not find child {} in system", identifiers[0]));
}

std::shared_ptr<InterconnectEdge> System::getInterconnectEdge(const std::string& identifier_list) {

  size_t openPos = identifier_list.find('<');
  size_t closePos = identifier_list.find('>');

  if (openPos == std::string::npos || closePos == std::string::npos || closePos <= openPos) {
    // Handle error case - throw exception
    throw errors::Key("Given identifiers do not represent an interconnect edge.");
  }

  std::string prev_resource_path = identifier_list.substr(0, openPos);
  std::string next_resource_path = identifier_list.substr(closePos + 1);
  std::string interconnect_name = identifier_list.substr(openPos + 1, closePos - openPos - 1);

  const auto& system_graph = node_->graph()->graph();
  for (auto edge : b::make_iterator_range(b::edges(system_graph))) {
    auto src = b::source(edge, system_graph);
    auto trg = b::target(edge, system_graph);
    auto src_node = std::dynamic_pointer_cast<ResourceNode>(system_graph[src]);
    auto trg_node = std::dynamic_pointer_cast<ResourceNode>(system_graph[trg]);
    auto edge_object = std::dynamic_pointer_cast<InterconnectEdge>(system_graph[edge]);
    if (src_node && trg_node && edge_object && src_node->getResourcePath() == prev_resource_path &&
        trg_node->getResourcePath() == next_resource_path && (interconnect_name.empty() || edge_object->name() == interconnect_name)) {
      edge_object->prev_resource(getResource(prev_resource_path));
      edge_object->next_resource(getResource(next_resource_path));
      return edge_object;
    }
  }

  throw errors::Runtime("Interconnect in routing yaml was not found in the system graph.");
}

void System::add_nested_subgraphs(const std::shared_ptr<ResourceNode>& resource, ResourceExtendedSubGraph::GraphType& curr_graph,
                                  int& resource_idx, int& subgraph_idx) {

  if (resource->vertices().empty()) {
    resource->id(resource_idx++);
    system_graph_->add_vertex(resource, curr_graph);
    return;
  }
  resource->id(subgraph_idx++);
  ResourceExtendedSubGraph::GraphType& sub_graph = system_graph_->add_subgraph(curr_graph, resource->to_string());
  for (const auto& [coord, vertex] : resource->vertices()) {
    add_nested_subgraphs(vertex, sub_graph, resource_idx, subgraph_idx);
  }
}

void System::construct_system_graph() {
  ResourceExtendedSubGraph::GraphType& root_graph = system_graph_->graph();
  int resource_idx = 0;
  int subgraph_idx = b::num_vertices(node_->graph()->graph());
  add_nested_subgraphs(node_, root_graph, resource_idx, subgraph_idx);  // adds nodes with the hierarchical subgraphs

  // adding edges
  auto node_graph = node_->graph();
  for (auto edge : b::make_iterator_range(b::edges(node_graph->graph()))) {
    auto [e, r] = b::add_edge(b::source(edge, node_graph->graph()), b::target(edge, node_graph->graph()), system_graph_->graph());
    system_graph_->graph()[e] = node_graph->graph()[edge];
  }
  // Give all of the ResourceNodes the id that corresponds to their vertex index
  system_graph_->update_graph_attributes();

  system_graph_->write_graph("debug/system_graph");
}