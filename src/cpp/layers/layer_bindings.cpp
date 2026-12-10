/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "layer_bindings.h"
#include <ghl/bindings/graph_bindings.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../utils/latency_bindings.h"
#include "argument.h"
#include "layer.h"
#include "sym_dim.h"

void layer_bindings(const py::module_& m) {
  py::class_<SymDim, std::shared_ptr<SymDim>>(m, "SymDim")
      .def(py::init<int>(), py::arg("concrete_int"))
      .def(py::init<const std::string&, int>(), py::arg("sym_int"), py::arg("hint") = -1)
      .def("isConcrete", &SymDim::isConcrete)
      .def("concreteInt", &SymDim::concreteInt)
      .def("symInt", &SymDim::symInt)
      .def("__deepcopy__", [](const SymDim& self, py::dict memo) { return SymDim(self); })
      .def("__str__",
           [](const SymDim& s) {
             if (s.isConcrete())
               return std::to_string(s.concreteInt());
             return s.symInt();
           })
      .def("__repr__", [](const SymDim& s) {
        if (s.isConcrete())
          return std::to_string(s.concreteInt());
        return s.symInt();
      });
  py::class_<argument>(m, "argument")
      .def(py::init<const std::string&, bool, const py::object&>(), py::arg("type"), py::arg("optional"),
           py::arg("constant_value") = py::none())
      .def("type", &argument::type)
      .def("optional", &argument::optional)
      .def("constantValue", py::overload_cast<const py::object&>(&argument::constantValue))
      .def("constantValue", py::overload_cast<>(&argument::constantValue, py::const_))
      .def("shape", py::overload_cast<std::vector<SymDim>>(&argument::shape))
      .def("shape", py::overload_cast<>(&argument::shape))
      .def("__str__",
           [](const argument& a) {
             py::gil_scoped_acquire gil;

             py::object repr = py::module_::import("builtins").attr("repr");

             // shape -> Python list so it prints nicely (requires <pybind11/stl.h>)
             py::list shape_py;
             for (const auto& d : a.shape()) {
               shape_py.append(py::cast(d));  // uses SymDim's __str__/__repr__ if defined
             }

             py::object val = a.constantValue();
             py::str val_s = val.is_none() ? py::str("None") : py::str(repr(val));

             return py::str("argument(type=") + py::str(a.type()) + py::str(", optional=") + py::str(a.optional() ? "True" : "False") +
                    py::str(", shape=") + py::str(shape_py) + py::str(", constant_value=") + val_s + py::str(")");
           })

      .def("__repr__", [](const argument& a) {
        // reuse __str__
        py::gil_scoped_acquire gil;
        return py::str(py::cast(a));
      });
  py::class_<VirtualNode, ghl::BaseNode, std::shared_ptr<VirtualNode>>(m, "VirtualNode")
      .def(py::init<int, const std::string&, const std::string&, argumentMap, TensorSizes, std::vector<SymDim>, int64_t, int64_t>(),
           py::arg("id"), py::arg("op_name"), py::arg("mapping"), py::arg("input_arguments"), py::arg("tensor_sizes"),
           py::arg("dynamic_dims"), py::arg("start_time") = -1, py::arg("end_time") = -1)
      .def("clone", &VirtualNode::clone)
      .def("opName", py::overload_cast<std::string_view>(&VirtualNode::opName))
      .def("opName", py::overload_cast<>(&VirtualNode::opName, py::const_))
      .def("mapping", py::overload_cast<const std::string&>(&VirtualNode::mapping))
      .def("mapping", py::overload_cast<>(&VirtualNode::mapping, py::const_))
      .def("tensorSizes", py::overload_cast<TensorSizes>(&VirtualNode::tensorSizes))
      .def("tensorSizes", py::overload_cast<int>(&VirtualNode::tensorSizes))
      .def("tensorSizes", py::overload_cast<>(&VirtualNode::tensorSizes, py::const_))
      .def("inputArguments", &VirtualNode::inputArguments)
      .def("unlocked", py::overload_cast<bool>(&VirtualNode::unlocked))
      .def("unlocked", py::overload_cast<>(&VirtualNode::unlocked, py::const_))
      .def("forward", &VirtualNode::forward)
      .def("dict", &VirtualNode::dict)
      .def("startTime", py::overload_cast<latency_t>(&VirtualNode::startTime))
      .def("startTime", py::overload_cast<>(&VirtualNode::startTime, py::const_))
      .def("endTime", py::overload_cast<latency_t>(&VirtualNode::endTime))
      .def("endTime", py::overload_cast<>(&VirtualNode::endTime, py::const_))
      .def("time", py::overload_cast<Interval>(&VirtualNode::time))
      .def("time", py::overload_cast<>(&VirtualNode::time, py::const_));

  py::class_<GlobalIOLayer, VirtualNode, std::shared_ptr<GlobalIOLayer>>(m, "GlobalIOLayer")
      .def(py::init<int, const std::string&, const TensorSizes&, std::vector<SymDim>, bool, bool, int64_t, int64_t>(), py::arg("id"),
           py::arg("name"), py::arg("tensor_sizes"), py::arg("dynamic_dims"), py::arg("is_input"), py::arg("list") = false,
           py::arg("start_time") = -1, py::arg("end_time") = -1)
      .def("clone", &GlobalIOLayer::clone)
      .def("isInput", &GlobalIOLayer::isInput)
      .def("inputArguments", &VirtualNode::inputArguments)
      .def("tensorSizes", py::overload_cast<TensorSizes>(&VirtualNode::tensorSizes))
      .def("tensorSizes", py::overload_cast<int>(&VirtualNode::tensorSizes))
      .def("tensorSizes", py::overload_cast<>(&VirtualNode::tensorSizes, py::const_))
      .def("unlocked", py::overload_cast<bool>(&VirtualNode::unlocked))
      .def("unlocked", py::overload_cast<>(&VirtualNode::unlocked, py::const_))
      .def("dict", &GlobalIOLayer::dict);
}