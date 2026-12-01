/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file black_box.cpp
 * @brief Isomorphism wrapping parts of graph in a blackbox node.
 *
 * This is unused and unfinished, it is better to blackbox subgraphs at the
 * python level. See examples in Llama example for blackboxing e.g. attention
 */
#include <pybind11/pybind11.h>
#include "../../../jobs/job.h"
#include "../../layer_job_graph.h"
#include "common/edge_comp_functions.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

namespace py = pybind11;

class BlackBox : public IsomorphismType {

 public:
  explicit BlackBox(const BaseLayerJobGraphType& input_graph) : IsomorphismType(input_graph) {};

  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const VertexDescriptor v1, const VertexDescriptor v2) {
      bool matched_op = matched_op_name()(G1, G2, v1, v2);
      bool matched_mapping = matched_job_mapping()(G1, G2, v1, v2);
      return matched_op && matched_mapping;
    };
  }

  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    throw errors::NotImplemented("Black box is an inplace transformation");
  }

  InPlaceUpdateFunction inplace_update_function() {
    return [](BaseLayerJobGraphType& graph, const BaseLayerJobGraphType& iso_graph, const IsoMap& isomorphism) {
      for (auto [key, iso_vec] : isomorphism) {
        std::cout << "Blackbox matched vertex " << iso_vec[0] << std::endl;
        auto v = std::dynamic_pointer_cast<VirtualNode>(graph[iso_vec[0]]);
        std::dynamic_pointer_cast<VirtualNode>(graph[iso_vec[0]])->unlocked(false);
      }
    };
  }
};

namespace black_box_register {
/**
 * @brief Factory function for creating BlackBox instances.
 *
 * Creates a BlackBox isomorphism by parsing a YAML file containing a subgraph
 * specification. The subgraph is loaded from the specified filename and used
 * to initialize the BlackBox instance.
 *
 * @param filename Path to the YAML file containing the subgraph specification.
 * @return Shared pointer to a new BlackBox instance.
 *
 * @note This isomorphism is unused and unfinished. It is better to blackbox
 *       subgraphs at the Python level (see Llama examples).
 */
std::shared_ptr<BlackBox> black_box_isomorphism(const std::string& filename) {
  BaseLayerJobGraphType input_graph;
  py::module pModule = py::module::import("tracesim.ads_interface.jobs");
  py::object pyGraph = pModule.attr("parse_jobs_yaml")(filename);
  auto graph = py::cast<LayerJobGraph&>(pyGraph);
  return std::make_shared<BlackBox>(graph.graph());
}

/**
 * @brief Isomorphism factory function for registration system.
 *
 * Lambda function that creates BlackBox instances. This function is registered
 * in the global isomorphism map and can be retrieved by name.
 *
 * @param kwargs Python keyword arguments. Expects "subgraph" key with path to
 *               YAML file containing the subgraph specification.
 * @return Shared pointer to a new BlackBox instance.
 */
isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  auto filename = kwargs["subgraph"].cast<std::string>();
  return black_box_isomorphism(filename);
};

REGISTER_ISOMORPHISM("black_box")
}  // namespace black_box_register