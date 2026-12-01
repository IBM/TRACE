/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "layer_job_graph_bindings.h"
#include <ghl/bindings/graph_bindings.h>
#include <ghl/graph/graph.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "edge.h"
#include "layer_job_graph.h"
#include "placement.h"

void layer_job_graph_bindings(py::module_& m) {
  py::class_<VertexPairType>(m, "EdgeDescriptor")
      .def(py::init<>())
      .def(py::init<int, int, EdgeType>(), py::arg("in_vertex"), py::arg("out_vertex"), py::arg("properties"))
      .def_readwrite("in_vertex", &VertexPairType::in_)
      .def_readwrite("out_vertex", &VertexPairType::out_);
  py::enum_<archive_type>(m, "archive_type").value("BINARY", archive_type::BINARY).value("JSON", archive_type::JSON);

  py::enum_<MappingPreference>(m, "MappingPreference")
      .value("ANALOG", MappingPreference::Analog)
      .value("DIGITAL", MappingPreference::Digital)
      .value("ANY", MappingPreference::Any);

  py::class_<LayerJobGraph, LayerJobGraphType, std::shared_ptr<LayerJobGraph>>(m, "LayerJobGraph")
      .def(py::init<>())
      .def(py::init<std::shared_ptr<System>&>())
      .def(py::init<BaseLayerJobGraphType>(), py::arg("graph"))
      .def(py::init<const std::vector<VertexType>&, const std::vector<VertexPairType>&, std::shared_ptr<System>&>(), py::arg("layers"),
           py::arg("layer_seds"), py::arg("system"))
      .def(
          "get_base_graph_by_reference", [](LayerJobGraph& g) -> BaseLayerJobGraphType& { return g.graph(); },
          py::return_value_policy::reference)
      .def("get_base_graph_by_value", [](LayerJobGraph& g) -> BaseLayerJobGraphType { return g.graph(); })
      .def("set_base_graph", &LayerJobGraph::set_base_graph)
      .def("print_dfs_graph", &LayerJobGraph::print_dfs_graph)
      .def("write_graph", &LayerJobGraph::write_graph, py::arg("filename"), py::arg("render_pdf"))
      .def("topological_sort_longest_path", &LayerJobGraph::topological_sort_longest_path)
      .def("execute", &LayerJobGraph::execute)
      .def("execute_restricted", &LayerJobGraph::execute_restricted)
      .def("generate_placement_yaml", &LayerJobGraph::generate_placement_yaml)
      .def("set_placement", &LayerJobGraph::set_placement)
      .def("place_jobs", &LayerJobGraph::place_jobs)
      .def("set_routing", &LayerJobGraph::set_routing)
      .def("map_jobs", &LayerJobGraph::map_jobs)
      .def("save_graph", &LayerJobGraph::save_graph)
      .def("merge", &LayerJobGraph::merge, py::arg("graph"), py::arg("subgraph_count"))
      .def("load_graph", &LayerJobGraph::load_graph);
}

void edge_bindings(const py::module_& m) {
  py::enum_<SchedulingDependencyType>(m, "SchedulingDependencyType")
      .value("ATOMIC", SchedulingDependencyType::ATOMIC)
      .value("SYNCHRONOUS", SchedulingDependencyType::SYNCHRONOUS)
      .value("UNSPECIFIED", SchedulingDependencyType::UNSPECIFIED);
  py::class_<Dependency, ghl::PrimitiveEdge, std::shared_ptr<Dependency>>(m, "Dependency")
      .def(py::init<int, std::string const&, bool, SchedulingDependencyType>(), py::arg("id") = -1, py::arg("argument_tag") = "",
           py::arg("data_dependency") = true, py::arg("scheduling_dependency_type") = SchedulingDependencyType::UNSPECIFIED)
      .def("argumentTag", py::overload_cast<std::string_view>(&Dependency::argumentTag))
      .def("argumentTag", py::overload_cast<>(&Dependency::argumentTag, py::const_))
      .def("schedulingDependencyType", py::overload_cast<>(&Dependency::schedulingDependencyType, py::const_))
      .def("schedulingDependencyType", py::overload_cast<SchedulingDependencyType>(&Dependency::schedulingDependencyType));
}

void resource_manager_bindings(const py::module_& m) {
  py::class_<ResourceManager>(m, "ResourceManager")
      .def_static("get_instance", &ResourceManager::getInstance, py::return_value_policy::reference)
      .def("init", &ResourceManager::init, py::arg("system"));
}
