/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "aten_bindings.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "aten.h"

void aten_bindings(py::module_& m) {
  m.def("execute_aten_op", &execute_aten_op);
  m.def("normalize_aten_op_name", normalize_aten_op_name);
}