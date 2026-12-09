/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "../../../jobs/job.h"
#include "../../../utils/iterators.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"
#include <format>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

class GroupedMMIsomorphism : public IsomorphismType {

public:
  explicit GroupedMMIsomorphism(const BaseLayerJobGraphType &input_graph)
      : IsomorphismType(input_graph) {}

  VertexCompFunction vertex_comp_function() { return matched_op_name(); }

  IsoMap specialize_isomorphism(const BaseLayerJobGraphType &graph,
                                const IsoMap &isomorphism) {
    return isomorphism;
  }

  BaseLayerJobGraphType
  construct_desired_graph(const BaseLayerJobGraphType &input_graph,
                          IsoMap &isomorphism) {
    BaseLayerJobGraphType ret_graph = input_graph;
    VertexDescriptor gu_v = 3;
    auto gu_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[gu_v]);
    VertexDescriptor cumsum_v = UINT64_MAX;
    VNodePtr cumsum_node = nullptr;
    std::set<VertexDescriptor> root_vs;
    std::set<VertexDescriptor> leaf_vs;
    std::map<VertexDescriptor, std::vector<VertexDescriptor>>
        corresponding_inner_vs;
    for (auto [v, node] : vertices_as_shared_ptr<VirtualNode>(ret_graph)) {
      if (node->opName() == "aten::cumsum") {
        cumsum_v = v;
        cumsum_node = node;
      } else if (b::in_degree(v, ret_graph) == 0) {
        root_vs.insert(v);
      } else if (b::out_degree(v, ret_graph) == 0)
        leaf_vs.insert(v);
      else
        corresponding_inner_vs[v] = {};
    }
    if (!cumsum_node)
      throw errors::Verify(
          "grouped_mm: matched subgraph has no aten::cumsum node");
    auto tt = py::cast<torch::Tensor>(cumsum_node->output());
    auto t = tt.to(torch::kCPU).contiguous();
    std::vector<int64_t> expert_list(t.data_ptr<int32_t>(),
                                     t.data_ptr<int32_t>() + t.numel());
    std::vector<int> selected_experts;
    int current_cum_sum = 0;
    for (size_t expert = 0; expert < (expert_list.size()); expert++) {
      if (expert_list[expert] != current_cum_sum) {
        selected_experts.push_back(expert);
        current_cum_sum = expert_list[expert];
      }
    }
    int num_sel_experts = gu_node->tensorSizes()[0][0].concreteInt();
    if (static_cast<int>(selected_experts.size()) != num_sel_experts)
      throw errors::Verify(
          std::format("grouped_mm: the routing selects {} distinct experts, "
                      "but the grouped matmul has {} rows",
                      selected_experts.size(), num_sel_experts));
    b::clear_out_edges(cumsum_v, ret_graph);
    for (VertexDescriptor root_v : root_vs) {
      auto root_node =
          std::dynamic_pointer_cast<VirtualNode>(ret_graph[root_v]);
      VertexDescriptor trg_v =
          b::target(*(b::out_edges(root_v, ret_graph).first), ret_graph);
      auto select_node = std::make_shared<VirtualNode>(
          -1, "aten::select.Tensor", "none",
          arg_init_list({{"self", {"Tensor", false, py::none()}},
                         {"dim", {"int", false, py::int_(selected_experts[0])}},
                         {"index", {"int", false, py::int_(0)}}}),
          std::vector<TensorSize>({root_node->tensorSizes()[0]}));
      auto select_v = b::add_vertex(select_node, ret_graph);
      corresponding_inner_vs[select_v] = {};
      ghl::update_edge_source(root_v, select_v, trg_v, ret_graph);
      b::add_edge(root_v, select_v, std::make_shared<Dependency>(-1, "self"),
                  ret_graph);
    }
    int tot_experts = cumsum_node->tensorSizes()[0][0].concreteInt();
    for (auto &[orig_v, corr_vs] : corresponding_inner_vs) {
      auto orig_node =
          std::dynamic_pointer_cast<VirtualNode>(ret_graph[orig_v]);
      if (orig_node->opName() == "trace_ops::grouped_mm")
        orig_node->opName("trace_ops::dense_layer");
      for (TensorSize &tensor_size : orig_node->tensorSizes())
        tensor_size.erase(tensor_size.begin());
      for (int copies = 1; copies < num_sel_experts; copies++) {
        auto new_node =
            std::dynamic_pointer_cast<VirtualNode>(orig_node->clone());
        if (new_node->opName() == "aten::select.Tensor") {
          new_node->inputArgument("index").constantValue(
              py::int_(selected_experts[copies]));
        }
        corr_vs.push_back(b::add_vertex(new_node, ret_graph));
      }
    }
    for (auto &[orig_v, corr_vs] : corresponding_inner_vs) {
      for (size_t corr_idx = 0; corr_idx < (corr_vs.size()); corr_idx++) {
        VertexDescriptor corr_v = corr_vs[corr_idx];
        for (auto [src_v, src_node, e, edge] :
             input_edges_as_shared_ptrs<VirtualNode, Dependency>(orig_v,
                                                                 ret_graph)) {
          if (root_vs.contains(src_v)) {
            b::add_edge(src_v, corr_v, edge->clone(), ret_graph);
          } else {
            VertexDescriptor corr_src_v =
                corresponding_inner_vs.at(src_v)[corr_idx];
            b::add_edge(corr_src_v, corr_v, edge->clone(), ret_graph);
          }
        }
      }
    }
    for (VertexDescriptor leaf_v : leaf_vs) {
      VertexDescriptor src_v =
          b::source(*(b::in_edges(leaf_v, ret_graph).first), ret_graph);
      auto src_node = std::dynamic_pointer_cast<VirtualNode>(ret_graph[src_v]);
      TensorSizes cat_tensor_size = src_node->tensorSizes();
      cat_tensor_size[0].insert(cat_tensor_size[0].begin(), num_sel_experts);
      auto cat_layer = std::make_shared<VirtualNode>(
          -1, "aten::cat", "none",
          arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}},
                         {"dim", {"int", true, py::int_(0)}}}),
          cat_tensor_size);
      VertexDescriptor cat_v = b::add_vertex(cat_layer, ret_graph);
      ghl::update_edge_source(src_v, cat_v, leaf_v, ret_graph);
      b::add_edge(src_v, cat_v, std::make_shared<Dependency>(-1, "tensors[0]"),
                  ret_graph);
      int cat_idx = 1;
      for (VertexDescriptor corr_v : corresponding_inner_vs[src_v]) {
        b::add_edge(corr_v, cat_v,
                    std::make_shared<Dependency>(
                        -1, std::format("tensors[{}]", cat_idx)),
                    ret_graph);
        cat_idx++;
      }
    }
    return ret_graph;
  }

  bool is_isomorphism_valid(const BaseLayerJobGraphType &graph,
                            const IsoMap &isomorphism) {
    return true;
  }

  // Reconnect all incoming/outgoing edges to their original targets/sources
  ReconstructEdgesFunction reconstruct_edges_function() {
    return [](const std::vector<EdgeReplacementStruct> &external_incoming_edges,
              const std::vector<EdgeReplacementStruct> &external_outgoing_edges,
              const std::vector<VertexDescriptor> &,
              const std::vector<VertexDescriptor> &,
              BaseLayerJobGraphType &graph) {
      for (auto &[src, _old_trg, new_trg, i_edge_properties] :
           external_incoming_edges) {
        b::add_edge(src, new_trg, i_edge_properties, graph);
      }
      for (auto &[trg, _old_src, new_src, o_edge_properties] :
           external_outgoing_edges) {
        b::add_edge(new_src, trg, o_edge_properties, graph);
      }
    };
  }
};

namespace grouped_mm_register {
std::shared_ptr<GroupedMMIsomorphism> grouped_mm_isomorphism() {
  BaseLayerJobGraphType input_graph;
  b::add_vertex(std::make_shared<VirtualNode>(0, "aten::index", "*"),
                input_graph);
  b::add_vertex(std::make_shared<GlobalIOLayer>(1, "gu_weights"), input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(2, "aten::cumsum", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(3, "trace_ops::grouped_mm", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(4, "aten::split", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(5, "trace_ops::getitem", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(6, "trace_ops::getitem", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(7, "aten::silu", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(8, "aten::mul", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(9, "aten::alias", "*"),
                input_graph);
  b::add_vertex(std::make_shared<GlobalIOLayer>(10, "d_weights"), input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(11, "trace_ops::grouped_mm", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(12, "aten::alias", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(13, "aten::mul", "*"),
                input_graph);
  b::add_vertex(std::make_shared<VirtualNode>(14, "aten::alias", "*"),
                input_graph);
  b::add_edge(0, 14, input_graph);  // input_node -> gu_node
  b::add_edge(14, 3, input_graph);  // input_node -> gu_node
  b::add_edge(1, 3, input_graph);   // gu_weights_node -> gu_node
  b::add_edge(2, 3, input_graph);   // offs_node -> gu_node
  b::add_edge(3, 4, input_graph);   // gu_node -> split_node
  b::add_edge(4, 5, input_graph);   // split_node -> getitem1_node
  b::add_edge(4, 6, input_graph);   // split_node -> getitem2_node
  b::add_edge(6, 7, input_graph);   // getitem2_node -> silu_node
  b::add_edge(7, 8, input_graph);   // silu_node -> mul1_node
  b::add_edge(5, 8, input_graph);   // getitem1_node -> mul1_node
  b::add_edge(8, 9, input_graph);   // mul1+node -> staging1_node
  b::add_edge(9, 11, input_graph);  // mul1_node -> d_node
  b::add_edge(10, 11, input_graph); // d_weights_node -> d_node
  b::add_edge(2, 11, input_graph);  // offs_node -> d_node
  b::add_edge(11, 12, input_graph); // d_node -> staging2_node
  b::add_edge(12, 13, input_graph); // staging2_node -> mul2_node
  return std::make_shared<GroupedMMIsomorphism>(input_graph);
}

isoFunctionSignature ret_isomorphism = [](const py::kwargs &kwargs) {
  return grouped_mm_isomorphism();
};

REGISTER_ISOMORPHISM("grouped_mm")
} // namespace grouped_mm_register