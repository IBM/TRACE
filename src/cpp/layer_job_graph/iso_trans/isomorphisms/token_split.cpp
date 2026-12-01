/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <boost/graph/connected_components.hpp>
#include "../../../jobs/job.h"
#include "../../edge.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

using UndirectedGraphType = ghl::UndirectedGraph<VertexType, EdgeType>;

using VertexDescriptor = IsomorphismType::VertexDescriptor;
using EdgeDescriptor = IsomorphismType::EdgeDescriptor;

std::vector<VertexDescriptor> io_slice_vertex(VertexDescriptor root_vertex, const BaseLayerJobGraphType& g) {
  std::vector<VertexDescriptor> slice_vertices;
  if (auto io = std::dynamic_pointer_cast<GlobalIOLayer>(g[root_vertex]); io == nullptr)
    return slice_vertices;
  for (EdgeDescriptor root_edge : b::make_iterator_range(b::out_edges(root_vertex, g))) {
    VertexDescriptor trg = b::target(root_edge, g);
    auto node = std::dynamic_pointer_cast<VirtualNode>(g[trg]);
    if (node->opName() != "aten::slice.Tensor")
      continue;
    auto slice_edge = std::static_pointer_cast<Dependency>(g[*b::in_edges(trg, g).first]);
    slice_vertices.push_back(trg);
  }
  return slice_vertices;
}

class TokenSplitIsomorphism : public IsomorphismType {
  int last_dim;
  int first_dim;

 public:
  explicit TokenSplitIsomorphism(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {}

  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const VertexDescriptor, const VertexDescriptor v2) {
      auto job2 = std::dynamic_pointer_cast<Job>(G2[v2]);
      bool is_mm = (job2 != nullptr && (job2->opName() == "aten::mm" || job2->opName() == "trace_ops::dense_layer"));
      if (is_mm && job2->tensorSizes(0).size() > 2)
        throw errors::NotImplemented("In what situation is the output tensor of an aten::mm greater than 2 dimensions?");
      return is_mm && job2->tensorSizes(0).size() > 1 && static_cast<int>(job2->tensorSizes(0)[0]) > 1;
    };
  }

  static IsoMap update_iso_and_subgraph(BaseLayerJobGraphType& sg, const std::vector<VertexDescriptor>& split_chain) {
    IsoMap replacement_iso;
    sg.clear();
    VertexDescriptor previous_vertex;
    for (size_t i = 0; i < split_chain.size(); i++) {
      auto job = std::make_shared<Job>();
      VertexDescriptor current_vertex = boost::add_vertex(job, sg);
      if (i > 0) {
        boost::add_edge(previous_vertex, current_vertex, std::make_shared<Dependency>(-1, "self"), sg);
      }
      replacement_iso[current_vertex].push_back(split_chain[i]);
      previous_vertex = current_vertex;
    }
    return replacement_iso;
  }

  // VertexDescriptor Predicate
  class JobAndDimFilter {
    UndirectedGraphType graph_;
    int dimension_;

   public:
    JobAndDimFilter(const UndirectedGraphType& graph = UndirectedGraphType(), int dimension = -1) : graph_(graph), dimension_(dimension) {}
    template <typename VertexDescriptor>
    bool operator()(const VertexDescriptor& v) const {
      auto node = std::dynamic_pointer_cast<VirtualNode>(graph_[v]);
      // If the current node is a reshape whose input is not 2 dimensions, this is the edge of the reachable nodes
      if (node->opName() == "aten::reshape" && node->inputArgument("self").shape().size() != 2)
        return false;

      return !(node == nullptr || node->opName() == "aten::alias" || node->opName() == "aten::cat" || node->tensorSizes(0).size() != 2 ||
               node->tensorSizes(0)[0] == 1 || node->tensorSizes(0)[1] != dimension_);
    }
  };

  /**
   * @brief Edge filter predicate for token split isomorphism graph filtering.
   *
   * EdgeFilter is used as a predicate with boost::filtered_graph during the
   * token split isomorphism transformation. This filter currently accepts all
   * edges (always returns true), meaning no edges are filtered out during the
   * graph filtering process.
   *
   * The filter is used in conjunction with JobAndDimFilter and ConnectedFilter
   * to create filtered views of the job graph that identify which nodes should
   * be split when processing token-level parallelism.
   *
   * @see TokenSplitIsomorphism
   * @see JobAndDimFilter
   * @see ConnectedFilter
   */
  struct EdgeFilter {
    /**
     * @brief Default constructor.
     */
    EdgeFilter() {}

    /**
     * @brief Filter predicate for edge inclusion.
     *
     * @tparam EdgeDescriptor The edge descriptor type (templated for flexibility).
     * @param e The edge descriptor to test.
     * @return Always returns true, accepting all edges.
     */
    template <typename EdgeDescriptor>
    bool operator()(const EdgeDescriptor& e) const {
      return true;
    }
  };

  // Vertex Predicate
  class ConnectedFilter {
    UndirectedGraphType graph_;
    int source_component_;
    std::vector<int> components_;

   public:
    ConnectedFilter(const UndirectedGraphType& graph = UndirectedGraphType(), int source_component = -1, std::vector<int> components = {})
        : graph_(graph), source_component_(source_component), components_(std::move(components)) {}
    template <typename VertexDescriptor>
    bool operator()(const VertexDescriptor& v) const {
      if (components_[v] == source_component_)
        return true;
      for (auto e : b::make_iterator_range(b::out_edges(v, graph_))) {
        VertexDescriptor target = b::target(e, graph_);
        if (components_[target] == source_component_)
          return true;
      }
      for (auto e : b::make_iterator_range(b::in_edges(v, graph_))) {
        VertexDescriptor source = b::source(e, graph_);
        if (components_[source] == source_component_)
          return true;
      }
      return false;
    }
  };

  IsoMap specialize_isomorphism(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) {
    VertexDescriptor v = isomorphism.at(0)[0];  // VertexDescriptor to expand from
    IsoMap new_isomorphism;
    UndirectedGraphType u_graph;
    b::copy_graph(graph, u_graph);  // Create an undirected graph to filter the original graph in all directions
    auto mm_job = std::dynamic_pointer_cast<Job>(graph[v]);
    first_dim = static_cast<int>(mm_job->tensorSizes(0)[0]);
    last_dim = static_cast<int>(mm_job->tensorSizes(0)[1]);
    // Graph filter visitor
    JobAndDimFilter job_and_dim_filter(u_graph, last_dim);

    EdgeFilter edge_filter;
    // Filter the graph for all jobs with the same last dim
    boost::filtered_graph<UndirectedGraphType, EdgeFilter, JobAndDimFilter> fg_f1(u_graph, edge_filter, job_and_dim_filter);

    // Find all components reachable from the starting vertex
    std::vector<int> component(boost::num_vertices(fg_f1), -1);
    b::connected_components(fg_f1, &component[0]);

    // Filter filtered jobs to only keep reachable jobs with same last dimension,
    // and their parents and children so that edges can be more easily reconnected
    ConnectedFilter connectedFilter(u_graph, component[v], component);
    boost::filtered_graph<UndirectedGraphType, EdgeFilter, ConnectedFilter> fg(u_graph, edge_filter, connectedFilter);

    int i = 0;
    for (auto v : boost::make_iterator_range(boost::vertices(fg))) {
      new_isomorphism[i++] = {v};
    }
    return new_isomorphism;
  }

  bool is_isomorphism_valid(const BaseLayerJobGraphType& graph, const IsoMap& isomorphism) { return true; }

  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    BaseLayerJobGraphType ng = input_graph;
    std::set<VertexDescriptor, std::greater<VertexDescriptor>> to_delete;
    std::map<VertexDescriptor, VertexDescriptor> cat_vertices;
    int num_vertices = b::num_vertices(input_graph);
    int num_splits = first_dim - 1;
    for (VertexDescriptor v : b::make_iterator_range(b::vertices(input_graph))) {
      auto node = std::dynamic_pointer_cast<VirtualNode>(input_graph[v]);
      if (b::in_degree(v, input_graph) == 0 || b::out_degree(v, input_graph) == 0)
        continue;
      if (node->opName() == "aten::slice.Tensor") {
        VertexDescriptor src = b::source(*b::in_edges(v, input_graph).first, input_graph);
        if (auto io = std::dynamic_pointer_cast<GlobalIOLayer>(input_graph[src]); io != nullptr)
          continue;
      }
      node->tensorSizes({{1, node->tensorSizes(0)[1]}});
    }
    for (int split = 0; split < num_splits; split++) {
      b::copy_graph(input_graph, ng);
      for (VertexDescriptor v : b::make_iterator_range(b::vertices(input_graph))) {
        ng[v + num_vertices * (split + 1)] = input_graph[v]->clone();
      }
    }
    BaseLayerJobGraphType iterable_graph = ng;
    auto dont_split = [](BaseLayerJobGraphType& g, VertexDescriptor v) {
      auto node = std::dynamic_pointer_cast<VirtualNode>(g[v]);
      if (std::vector<VertexDescriptor> slice_vertices = io_slice_vertex(v, g); !slice_vertices.empty())
        v = slice_vertices[0];
      return std::static_pointer_cast<Dependency>(g[*b::out_edges(v, g).first])->argumentTag() == "mat2" ||
             node->tensorSizes(0).size() != 2;
    };
    for (VertexDescriptor v : b::make_iterator_range(b::vertices(iterable_graph))) {
      if (b::in_degree(v, ng) == 0) {  // Is root
        if (dont_split(ng, v)) {
          if (v >= num_vertices) {
            if (std::vector<VertexDescriptor> slice_vertices = io_slice_vertex(v, ng); !slice_vertices.empty()) {
              for (VertexDescriptor slice_vertex : slice_vertices) {
                for (EdgeDescriptor e : b::make_iterator_range(b::out_edges(slice_vertex, iterable_graph)))
                  ghl::update_edge_source(slice_vertex, slice_vertex % num_vertices, b::target(e, ng), ng);
                to_delete.insert(slice_vertex);
              }
            } else {
              for (EdgeDescriptor e : b::make_iterator_range(b::out_edges(v, iterable_graph)))
                ghl::update_edge_source(v, v % num_vertices, b::target(e, ng), ng);
            }
          }
        } else {
          int slice = v / num_vertices;
          auto node = std::dynamic_pointer_cast<VirtualNode>(ng[v]);
          int slice_dim = static_cast<int>(node->tensorSizes(0)[1]);
          auto slice_job = std::make_shared<VirtualNode>(-1, "aten::slice.Tensor", "none",
                                                         arg_init_list({{"self", {"Tensor", false, py::none()}},
                                                                        {"dim", {"int", false, py::int_(0)}},
                                                                        {"start", {"int", false, py::int_(slice)}},
                                                                        {"end", {"int", false, py::int_(slice + 1)}}}),
                                                         tensor_size_init({{1, slice_dim}}));
          VertexDescriptor new_slice = b::add_vertex(slice_job, ng);
          for (EdgeDescriptor e : b::make_iterator_range(b::out_edges(v, iterable_graph)))
            if (b::out_degree(b::target(e, ng), ng) != 0)  // Don't connect leaves
              ghl::update_edge_source(v, new_slice, b::target(e, ng), ng);
          b::add_edge(v % num_vertices, new_slice, std::make_shared<Dependency>(-1, "self"), ng);
        }

        if (v >= num_vertices)
          to_delete.insert(v);
      }
    }

    for (VertexDescriptor v : b::make_iterator_range(b::vertices(iterable_graph))) {
      if (b::out_degree(v, iterable_graph) == 0) {  // Is leaf
        int cat = v / num_vertices;
        for (EdgeDescriptor e : b::make_iterator_range(b::in_edges(v, iterable_graph))) {
          VertexDescriptor src = b::source(e, iterable_graph);
          if (b::in_degree(src, iterable_graph) == 0)  // Don't connect roots
            continue;
          if (v < num_vertices) {
            if (!cat_vertices.contains(src)) {
              auto concat_layer = std::make_shared<VirtualNode>(
                  -1, "aten::cat", "none",
                  arg_init_list({{"tensors", {"List[Tensor]", false, py::none()}}, {"dim", {"int", true, py::int_(0)}}}),
                  tensor_size_init({{first_dim, last_dim}}));
              cat_vertices[src] = b::add_vertex(concat_layer, ng);
            }
            ghl::update_edge_source(src, cat_vertices.at(src), v, ng);
          }
          VertexDescriptor c_v = cat_vertices.at(src % num_vertices);
          if (auto [_, exists] = b::edge(src, c_v, ng); !exists)
            b::add_edge(src, c_v, std::make_shared<Dependency>(-1, std::format("tensors[{}]", cat)), ng);
          b::remove_edge(src, v, ng);
        }
        if (v >= num_vertices)
          to_delete.insert(v);
      }
    }
    for (VertexDescriptor v : to_delete) {
      b::clear_vertex(v, ng);
      b::remove_vertex(v, ng);
    }
    return ng;
  }

  ReconstructEdgesFunction reconstruct_edges_function() {
    return [*this](const std::vector<EdgeReplacementStruct>& external_incoming_edges,
                   const std::vector<EdgeReplacementStruct>& external_outgoing_edges, const std::vector<VertexDescriptor>& roots,
                   const std::vector<VertexDescriptor>& leaves, BaseLayerJobGraphType& graph) {
      for (auto& [src, _old_trg, new_trg, i_edge_properties] : external_incoming_edges)
        boost::add_edge(src, new_trg, i_edge_properties, graph);
      for (auto& [trg, _old_src, _new_src, o_edge_properties] : external_outgoing_edges)
        boost::add_edge(_new_src, trg, o_edge_properties, graph);
    };
  }
};
namespace token_split_register {
std::shared_ptr<TokenSplitIsomorphism> token_split_isomorphism() {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<Job>();
  boost::add_vertex(job, input_graph);
  return std::make_shared<TokenSplitIsomorphism>(input_graph);
}

isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return token_split_isomorphism();
};

REGISTER_ISOMORPHISM("token_split")
}  // namespace token_split_register
