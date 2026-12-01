/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "aten.h"
#include <ATen/ATen.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/jit/runtime/operator.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <map>

const std::map<std::string, std::string, std::less<>> aten_op_map = {
    {"aten::slice.Tensor", "aten::slice"}, {"aten::transpose.int", "aten::transpose"}, {"aten::add.Tensor", "aten::add"},
    {"aten::sub.Tensor", "aten::sub"},     {"aten::divide.Scalar", "aten::div"},       {"aten::flatten.using_ints", "aten::flatten"}};

const std::string& normalize_aten_op_name(const std::string& name) {
  if (auto it = aten_op_map.find(name); it != aten_op_map.end())
    return it->second;
  return name;
}

py::object execute_aten_op(const std::string& op_name, const py::args& args, const py::kwargs& kwargs) {
  std::string updated_op_name = normalize_aten_op_name(op_name);
  if (op_name == "aten::view") {  // Replace view with reshape ops to handle non-contiguous data regions.
    kwargs["shape"] = kwargs["size"];
    kwargs.attr("pop")("size");
    updated_op_name = "aten::reshape";
  }

  if ((op_name.find("aten::") == std::string::npos) && (op_name.find("trace_ops::") == std::string::npos)) {
    py::object empty_obj;
    return empty_obj;
  }
  auto symbol = c10::Symbol::fromQualString(updated_op_name);
  const auto sorted_ops = torch::jit::getAllSortedOperatorsFor(symbol);
  auto result = _get_operation_for_overload_or_packet(sorted_ops, symbol, args, kwargs, false);
  return result;
}