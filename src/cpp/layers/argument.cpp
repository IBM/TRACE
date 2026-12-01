/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "argument.h"
#include <ghl/cereal/cereal.h>
#include <ghl/cereal/pybind11.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "sym_dim.h"

using py::literals::operator""_a;

argument::argument(const std::string& type, bool optional)
    : type_(type), optional_(optional), constant_value_(std::make_shared<py::object>(py::none())) {}

argument::argument(const std::string& type, bool optional, const py::object& constant_value, std::vector<SymDim> shape)
    : type_(type),
      optional_(optional),
      constant_value_(std::make_shared<py::object>(std::move(constant_value))),
      shape_(std::move(shape)) {}

py::object argument::constantValue() const {
  return *constant_value_;
}
void argument::constantValue(const py::object& constant_value) {
  py::object copy_module = py::module::import("copy");
  py::object deep_copied_object = copy_module.attr("deepcopy")(constant_value);
  constant_value_ = std::make_shared<py::object>(deep_copied_object);
}

py::dict argument::dict() {
  auto dict = py::dict("type"_a = type_, "optional"_a = optional_);
  if (!constant_value_->is(py::none()))
    dict["value"] = py::str(*constant_value_);
  return dict;
}

SERIALIZE_BASE(argument, CEREAL_NVP(type_), CEREAL_NVP(optional_), CEREAL_NVP(constant_value_))
CEREAL_REGISTER_DYNAMIC_INIT(argument)