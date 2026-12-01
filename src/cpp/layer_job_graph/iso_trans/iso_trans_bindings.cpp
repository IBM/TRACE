/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "iso_trans_bindings.h"
#include <pybind11/pybind11.h>
#include "../layer_job_graph.h"
#include "isomorphisms/apply_isomorphism.h"
#include "transformations/apply_transformation.h"

void iso_trans_bindings(py::module_& m) {
  m.def(
      "apply_isomorphism",
      [](LayerJobGraph& graph, const std::string& isomorphism_name, const py::kwargs& kwargs) {
        auto isomorphism = get_isomorphism(isomorphism_name, kwargs);
        if (kwargs.contains("can_overlap"))
          apply_isomorphism(graph, isomorphism, std::nullopt, kwargs["can_overlap"].cast<bool>());
        else if (isomorphism->inplace_update_function().has_value())
          apply_isomorphism(graph, isomorphism, std::nullopt, true);
        else
          apply_isomorphism(graph, isomorphism);
      },
      py::arg("graph"), py::arg("isomorphism_name"));
  m.def(
      "apply_transformation",
      [](LayerJobGraph& graph, const std::string& transformation_name, const py::kwargs& kwargs) {
        kwargs["layer_job_graph"] = graph;
        apply_transformation(transformation_name, kwargs);
      },
      py::arg("graph"), py::arg("transformation_name"));
}