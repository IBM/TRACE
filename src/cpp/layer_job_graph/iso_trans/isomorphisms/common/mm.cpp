/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "mm.h"
#include "../../../../jobs/job.h"
#include "../../../../layers/layer.h"
#include "../../../edge.h"
#include "../../../layer_job_graph.h"

using namespace std;
namespace b = boost;

BaseLayerJobGraphType mm_graph(std::string mm_layer_type) {
  BaseLayerJobGraphType graph;
  auto input_layer = std::make_shared<VirtualNode>(0, "*", "*");
  auto weight_layer = std::make_shared<VirtualNode>(1, "*", "*");
  auto mm_layer = std::make_shared<VirtualNode>(2, mm_layer_type, "*");
  b::add_vertex(input_layer, graph);
  b::add_vertex(weight_layer, graph);
  b::add_vertex(mm_layer, graph);
  b::add_edge(0, 2, graph);  // input_layer -> mm_layer
  b::add_edge(1, 2, graph);  // weight_layer -> mm_layer
  return graph;
}

mmVertices identify_mm_vertices(const BaseLayerJobGraphType& graph, bool strict) {
  mmVertices mm_vertices;

  // First look for matmul or dense layer
  for (auto v : b::make_iterator_range(b::vertices(graph))) {
    if (b::in_degree(v, graph) != 2)
      continue;
    if (auto mm_layer = std::dynamic_pointer_cast<Job>(graph[v]);
        mm_layer && (mm_layer->opName() == "aten::mm" || mm_layer->opName() == "trace_ops::dense_layer" ||
                     mm_layer->opName() == "trace_ops::grouped_mm")) {
      mm_vertices.mm_vertex = v;
      break;
    }
  }
  // If we didn't find a matmul or dense layer, return invalid vertices
  if (mm_vertices.mm_vertex == ULONG_MAX) {
    if (strict)
      throw errors::Runtime("Expected to find matmul or dense in identify_mm_vertices");
    return mm_vertices;
  }

  // Find other vertices, iterate over edges because easier
  for (auto edge : b::make_iterator_range(b::edges(graph))) {
    std::string edge_tag = std::static_pointer_cast<Dependency>(graph[edge])->argumentTag();
    auto src_v = b::source(edge, graph);
    auto trg_v = b::target(edge, graph);
    if (edge_tag == "mat2") {
      mm_vertices.weight_vertex = src_v;
    } else if (edge_tag == "self" && trg_v == mm_vertices.mm_vertex) {
      mm_vertices.input_vertex = src_v;
    } else if (edge_tag == "other" && (trg_v == mm_vertices.mm_vertex || src_v == mm_vertices.mm_vertex)) {
      // Already recorded matmul/dense
    } else if (edge_tag == "self" && b::in_degree(src_v, graph) == 0) {
      mm_vertices.bias_io_vertex = src_v;
      mm_vertices.bias_vertex = trg_v;
    } else if (edge_tag == "self" && check_if_activation(trg_v, graph)) {
      mm_vertices.activation_vertex = trg_v;
    } else if (edge_tag == "self" && b::out_degree(trg_v, graph) == 0) {
      // Don't record the output vertex
    } else {
      if (strict)
        throw errors::NotImplemented("Unrecognized vertex in identify_mm_structure_vertices");
    }
  }
  return mm_vertices;
}

Vertex check_if_constant_add(Vertex v, const BaseLayerJobGraphType& graph) {
  if (auto maybe_bias = std::dynamic_pointer_cast<Job>(graph[v]); maybe_bias != nullptr && maybe_bias->opName() == "aten::add") {
    for (auto e : b::make_iterator_range(b::in_edges(v, graph))) {
      Vertex src = b::source(e, graph);
      if (auto io = std::dynamic_pointer_cast<GlobalIOLayer>(graph[src]); io != nullptr)
        return src;
    }
  }
  return ULONG_MAX;
}

bool check_if_activation(Vertex v, const BaseLayerJobGraphType& graph) {
  static const std::set<std::string> activation_types = {"aten::gelu", "aten::relu", "aten::silu"};
  auto act = std::dynamic_pointer_cast<Job>(graph[v]);
  return act != nullptr && activation_types.count(act->opName()) != 0;
}

bool check_if_oversize(const BaseLayerJobGraphType& graph, int max_val, tw tall_or_wide) {
  if (mmVertices mm_vertices = identify_mm_vertices(graph); mm_vertices.mm_vertex != ULONG_MAX) {
    auto mm_node = std::dynamic_pointer_cast<Job>(graph[mm_vertices.mm_vertex]);
    auto weight_node = std::dynamic_pointer_cast<VirtualNode>(graph[mm_vertices.weight_vertex]);
    int check_dim = 0;
    if (tall_or_wide == tw::WIDE)
      check_dim = (mm_node->opName() == "trace_ops::dense_layer") ? 0 : 1;
    else
      check_dim = (mm_node->opName() == "trace_ops::dense_layer") ? 1 : 0;
    if (weight_node->tensorSizes(0)[check_dim].concreteInt() > max_val) {
      return true;
    }
  }
  return false;
}
