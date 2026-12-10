/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "system_bindings.h"
#include <ghl/bindings/graph_bindings.h>
#include <ghl/graph/subgraph.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "edge.h"
#include "implementor.h"
#include "op.h"
#include "resource_node.h"
#include "system.h"

void op_bindings(const py::module_& m) {
  py::class_<Op, StatefulResourceNode, std::shared_ptr<Op>>(m, "Op")
      .def(py::init<int, const std::string&, const std::string&, int, int, int, int, const std::string&, float, float, float, bool, bool,
                    bool>(),
           py::arg("id"), py::arg("name"), py::arg("type"), py::arg("width"), py::arg("pipeline_stages"), py::arg("base_latency"),
           py::arg("pipeline_latency"), py::arg("latency_lambda") = "", py::arg("static_energy"), py::arg("dynamic_energy"),
           py::arg("area"), py::arg("stationary"), py::arg("staging"), py::arg("gatable"))
      .def("cloneResource", &Op::cloneResource)
      .def("width", &Op::width)
      .def("baseLatency", &Op::baseLatency)
      .def("pipelineStages", py::overload_cast<int>(&Op::pipelineStages))
      .def("pipelineStages", py::overload_cast<>(&Op::pipelineStages, py::const_))
      .def("area", &Op::area)
      .def("stationary", &Op::stationary);
}

void implementor_bindings(const py::module_& m) {
  py::class_<Implementor, std::shared_ptr<Implementor>>(m, "Implementor")
      .def(py::init<const std::string&, const std::string&, const std::unordered_set<std::string>&, int,
                    const std::vector<std::pair<std::string, py::kwargs>>&>(),
           py::arg("name"), py::arg("type"), py::arg("tags"), py::arg("width"), py::arg("transformations"));
}

void resource_node_bindings(const py::module_& m) {
  py::class_<Coordinate2D>(m, "Coordinate2D")
      .def(py::init<int, int>())
      .def(py::init<std::pair<int, int>>())
      .def("x", &Coordinate2D::x)
      .def("y", &Coordinate2D::y)
      .def(py::self == py::self)
      .def(py::self < py::self)
      .def(py::self <= py::self)
      .def(py::self > py::self)
      .def(py::self >= py::self)
      .def("__str__",
           [](const Coordinate2D& f) {
             return static_cast<std::string>(f);  // calls your conversion op
           })
      .def("__repr__", [](const Coordinate2D& f) {
        // Keep repr unambiguous; you can also call your conversion here if you want
        return "<Coordinate2D " + static_cast<std::string>(f) + ">";
      });
  py::class_<ResourceNode, ghl::BaseNode, std::shared_ptr<ResourceNode>>(m, "ResourceNode")
      .def(py::init<const std::string&, const std::vector<std::pair<Coordinate2D, std::shared_ptr<ResourceNode>>>&,
                    const std::vector<std::pair<PairOfCoords, std::shared_ptr<const InterconnectEdge>>>&,
                    const std::vector<std::shared_ptr<Op>>&, int, const std::string&>())
      .def("cloneResource", &ResourceNode::cloneResource)
      .def("verify", &ResourceNode::verify)
      .def("parent", py::overload_cast<const std::shared_ptr<ResourceNode>&>(&ResourceNode::parent))
      .def("parent", py::overload_cast<>(&ResourceNode::parent, py::const_));
  py::class_<StatefulResourceNode, ResourceNode, std::shared_ptr<StatefulResourceNode>>(m, "StatefulResourceNode")
      .def(py::init<const std::string&, const std::string&, int, const std::string&>(), py::arg("name"), py::arg("type"),
           py::arg("base_latency"), py::arg("latency_lambda") = "");
}

void interconnect_edge_bindings(const py::module_& m) {
  py::enum_<InterconnectEdgeType>(m, "InterconnectEdgeType")
      .value("UNI", InterconnectEdgeType::UNI)
      .value("BI", InterconnectEdgeType::BI)
      .value("DUAL", InterconnectEdgeType::DUAL);
  py::class_<InterconnectEdge, std::shared_ptr<InterconnectEdge>>(m, "InterconnectEdge")
      .def(py::init<unsigned, unsigned, const std::string&, const std::string&, InterconnectEdgeType, int, latency_t, int,
                    const std::string&, bool, float, float, bool, SchedulingDependencyType, const std::string&, uint64_t>(),
           py::arg("src"), py::arg("trg"), py::arg("name") = "", py::arg("type") = "",
           py::arg("interconnect_edge_type") = InterconnectEdgeType::BI, py::arg("width") = 0, py::arg("base_latency") = 0,
           py::arg("pipeline_stages") = -1, py::arg("latency_lambda") = "", py::arg("staging") = true, py::arg("dynamic_energy") = 0.0f,
           py::arg("static_energy") = 0.0f, py::arg("gatable") = false,
           py::arg("following_edge_type") = SchedulingDependencyType::UNSPECIFIED, py::arg("report_category") = "uncategorized",
           py::arg("channels") = static_cast<uint64_t>(1))
      .def("width", &InterconnectEdge::width)
      .def("base_latency", &InterconnectEdge::base_latency)
      .def("pipelineStages", py::overload_cast<int>(&InterconnectEdge::pipelineStages))
      .def("pipelineStages", py::overload_cast<>(&InterconnectEdge::pipelineStages, py::const_))
      .def("channels", py::overload_cast<>(&InterconnectEdge::channels, py::const_))
      .def("channels", py::overload_cast<uint64_t>(&InterconnectEdge::channels));
}

void system_bindings(const py::module_& m) {
  py::class_<System, std::shared_ptr<System>>(m, "System")
      .def(py::init<const std::shared_ptr<ResourceNode>&, const std::map<std::string, std::shared_ptr<Implementor>, std::less<>>&,
                    const std::map<std::string, std::vector<std::string>, std::less<>>&>())
      .def("resource_node", &System::resource_node)
      .def("ops", &System::ops)
      .def("implementations", &System::implementations)
      .def("graph", &System::graph)
      .def("getResource", &System::getResource)
      .def("verify", &System::verify);
}
