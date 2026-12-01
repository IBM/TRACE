/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "layer.h"
#include <ghl/cereal/cereal.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <spdlog/spdlog.h>
#include "../aten/aten.h"
#include "../utils/errors.h"

namespace py = pybind11;

argument& VirtualNode::inputArgument(const std::string& arg_name, bool strict) {
  if (auto it = input_arguments_.find(arg_name); it != input_arguments_.end())
    return it->second;
  if (strict)
    throw errors::Runtime(std::format("Argument {} not found in layer {} of type {}", arg_name, id(), opName()));
  return input_arguments_[arg_name];
}

py::object VirtualNode::forward(const py::args& args, const py::kwargs& kwargs) {
  spdlog::debug("Executing kernel for op: {0}", op_name_);
  if ((op_name_.find("aten::") != std::string::npos) || (op_name_.find("trace_ops::") != std::string::npos)) {
    py::object ret = execute_aten_op(opName(), args, kwargs);
    if (!dynamic_dims_.empty()) {
      if (dynamic_dims_.size() > 1)
        throw errors::Verify("When are there more than one dynamic dim in forward?");
      dynamic_dims_[0].set(py::cast<int>(ret));
    }
    return ret;
  } else {
    throw errors::Verify("When is this ever hit?");
    return py::cast(dynamic_dims_[0].resolve());
  }
}

py::dict VirtualNode::dict() {
  py::dict dict;
  dict["id"] = id();
  dict["node_type"] = "VirtualNode";
  dict["mapping"] = mapping_;
  dict["op_name"] = op_name_;
  dict["tensor_sizes"] = tensor_sizes_;
  dict["dynamic_dims"] = dynamic_dims_;
  dict["start_time"] = start_time_.value();
  dict["end_time"] = end_time_.value();
  py::dict args;
  for (auto& [input_name, argument] : input_arguments_)
    args[py::str(input_name)] = argument.dict();
  dict["input_arguments"] = args;
  return dict;
}

GlobalIOLayer::GlobalIOLayer(int id, const std::string& name, const TensorSizes& tensor_sizes, std::vector<SymDim> dynamic_dims,
                             bool is_input, bool list, latency_t start_time, latency_t end_time)
    : VirtualNode(id, list ? "trace_ops::passthrough_list" : "kwarg", name,
                  arg_init_list{{"self", {list ? "List[Tensor]" : "Tensor", false, py::none()}}}, tensor_sizes, dynamic_dims, start_time,
                  end_time),
      is_input_(is_input) {};

py::dict GlobalIOLayer::dict() {
  py::dict dict = VirtualNode::dict();
  dict["node_type"] = "GlobalIOLayer";
  dict["is_input"] = is_input_;
  return dict;
}

SERIALIZE_CHILD(VirtualNode, ghl::BaseNode, CEREAL_NVP(op_name_), CEREAL_NVP(mapping_), CEREAL_NVP(input_arguments_),
                CEREAL_NVP(tensor_sizes_), CEREAL_NVP(unlocked_))
SERIALIZE_CHILD(GlobalIOLayer, VirtualNode, CEREAL_NVP(is_input_))
CEREAL_REGISTER_DYNAMIC_INIT(layer)