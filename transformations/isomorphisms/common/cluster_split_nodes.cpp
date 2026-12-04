/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "../../../../layers/layer.h"
#include "../../../../utils/errors.h"
#include "../../../edge.h"
#include "cluster_split.h"
#include <format>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace b = boost;

namespace {

int divide_exactly(int value, int divisor, const std::string &what) {
  if (value % divisor != 0)
    throw errors::Runtime(
        std::format("split_wide_mm_cluster: {} {} is not divisible by {}", what,
                    value, divisor));
  return value / divisor;
}

void set_batch_index(VirtualNode &node, std::optional<int> batch_index) {
  if (batch_index)
    node.inputArgument("batch_index", false) =
        argument("info", true, py::int_(*batch_index));
}

} // namespace

void scale_cluster_node(VirtualNode &node, int n_splits) {
  for (TensorSize &tensor_size : node.tensorSizes()) {
    SymDim &last = tensor_size.back();
    last = SymDim(
        divide_exactly(static_cast<int>(last), n_splits,
                       std::format("last dimension of {}", node.opName())));
  }
  if (node.opName() == "aten::reshape")
    node.inputArgument("shape", false) =
        argument("List[int]", true, py::cast(node.tensorSizes(0)));
  if (node.opName() == "aten::split") {
    int split_size =
        py::cast<int>(node.inputArgument("split_size", true).constantValue());
    node.inputArgument("split_size", false) =
        argument("int", false,
                 py::int_(divide_exactly(split_size, n_splits, "split_size")));
  }
}

std::vector<int> compute_split_sizes(int total, int n_splits) {
  std::vector<int> splits(n_splits, total / n_splits);
  for (int i = 0; i < total % n_splits; i++)
    splits[i]++;
  return splits;
}

std::shared_ptr<VirtualNode> make_weight_slice(int start, int rows, int columns,
                                               std::optional<int> batch_index) {
  auto slice = std::make_shared<VirtualNode>(
      -1, "aten::slice.Tensor", "none",
      arg_init_list({{"self", {"Tensor", false, py::none()}},
                     {"dim", {"int", false, py::int_(0)}},
                     {"start", {"int", false, py::int_(start)}},
                     {"end", {"int", false, py::int_(start + rows)}}}),
      TensorSizes({{rows, columns}}));
  set_batch_index(*slice, batch_index);
  return slice;
}

Vertex add_interleaved_weights(BaseLayerJobGraphType &graph,
                               Vertex weight_vertex, int n_splits, int rows,
                               int columns, std::optional<int> batch_index) {
  const int n_blocks = 2 * n_splits;
  const std::vector<int> block_rows = compute_split_sizes(rows, n_blocks);
  std::vector<Vertex> blocks;
  int current_offset = 0;
  for (int i = 0; i < n_blocks; i++) {
    blocks.push_back(b::add_vertex(
        make_weight_slice(current_offset, block_rows[i], columns, batch_index),
        graph));
    current_offset += block_rows[i];
  }

  auto concat = std::make_shared<VirtualNode>(
      -1, "aten::cat", "none",
      arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}},
                     {"dim", {"int", false, py::int_(0)}}}),
      TensorSizes({{rows, columns}}));
  set_batch_index(*concat, batch_index);
  Vertex concat_vertex = b::add_vertex(concat, graph);

  // Block order of the concatenation: first half [0], second half [0], first
  // half [1], second half [1], ...
  for (int i = 0; i < n_splits; i++)
    for (int half = 0; half < 2; half++) {
      Vertex block = blocks[i + half * n_splits];
      b::add_edge(weight_vertex, block,
                  std::make_shared<Dependency>(-1, "self"), graph);
      b::add_edge(block, concat_vertex,
                  std::make_shared<Dependency>(
                      -1, std::format("tensors[{}]", 2 * i + half)),
                  graph);
    }
  return concat_vertex;
}
