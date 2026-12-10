/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "broadcast_concat.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../../layers/layer.h"
#include "../../../edge.h"

void broadcast_to_vertices(Vertex source, const std::vector<Vertex>& targets, const std::vector<std::string>& edge_names,
                           BaseLayerJobGraphType& graph) {
  auto source_layer = std::dynamic_pointer_cast<VirtualNode>(graph[source]);
  assert(source_layer != nullptr);
  TensorSize tensor_size = source_layer->tensorSizes(0);
  Vertex base_vertex = source;
  int tensor_size_prod;
  if (tensor_size.size() > 1) {
    tensor_size_prod = 1;
    for (auto dim_size : tensor_size) {
      tensor_size_prod *= static_cast<int>(dim_size);
    }
    auto flatten_layer = std::make_shared<VirtualNode>(
        -1, "aten::flatten.using_ints", "none",
        arg_init_list(
            {{"self", {"Tensor", false, py::none()}}, {"start_dim", {"int", true, py::int_(0)}}, {"end_dim", {"int", true, py::int_(-1)}}}),
        tensor_size_init({{tensor_size_prod}}));
    auto flatten_vertex = boost::add_vertex(flatten_layer, graph);
    boost::add_edge(source, flatten_vertex, std::make_shared<Dependency>(-1, "self"), graph);
    base_vertex = flatten_vertex;
  } else {
    tensor_size_prod = static_cast<int>(tensor_size.at(0));
  }
  int total_size = 0;
  for (const auto target : targets) {
    auto target_layer = std::dynamic_pointer_cast<VirtualNode>(graph[target]);
    assert(target_layer->tensorSizes(0).size() == 1);  // TODO: Add support for multiple dimensions.
    total_size = total_size + static_cast<int>(target_layer->tensorSizes(0).at(0));
  }
  if (total_size > tensor_size_prod) {
    assert(total_size % tensor_size_prod == 0);
    auto broadcast_layer =
        std::make_shared<VirtualNode>(-1, "aten::repeat", "none",
                                      arg_init_list({
                                          {"self", {"Tensor", false, py::none()}},
                                          {"repeats", {"List[int]", false, py::cast(std::vector<int64_t>{total_size / tensor_size_prod})}},
                                      }),
                                      tensor_size_init({{total_size}}));
    auto broadcast_vertex = boost::add_vertex(broadcast_layer, graph);
    boost::add_edge(base_vertex, broadcast_vertex, std::make_shared<Dependency>(-1, "self"), graph);
    base_vertex = broadcast_vertex;
  }
  int current_offset = 0;
  int idx = 0;
  for (const auto target : targets) {
    auto target_layer = std::dynamic_pointer_cast<VirtualNode>(graph[target]);
    int offset = static_cast<int>(target_layer->tensorSizes(0).at(0));
    auto slice_layer = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                     arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                    {"dim", {"int", false, py::int_(0)}},
                                                                    {"start", {"int", false, py::int_(current_offset)}},
                                                                    {"end", {"int", false, py::int_(current_offset + offset)}}}),
                                                     tensor_size_init({{offset}}));
    auto slice_vertex = boost::add_vertex(slice_layer, graph);
    boost::add_edge(base_vertex, slice_vertex, std::make_shared<Dependency>(-1, "self"), graph);
    boost::add_edge(slice_vertex, target, std::make_shared<Dependency>(-1, edge_names.at(idx)), graph);  // This is hardcoded.
    current_offset += offset;
    idx++;
  }
}

void concat_from_vertices(std::vector<Vertex> sources, Vertex target, BaseLayerJobGraphType& graph) {
  // TODO: Implement this.
}