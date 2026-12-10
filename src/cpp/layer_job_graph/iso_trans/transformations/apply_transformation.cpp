/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "apply_transformation.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../jobs/job.h"
#include "../../../system/implementor.h"
#include "../../../system/system.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

void apply_transformation(const std::string& transformation_name, const py::kwargs& kwargs) {
  const auto& transformations = get_transformation_map();
  if (auto it = transformations.find(transformation_name); it != transformations.end()) {
    it->second(kwargs);
  } else {
    spdlog::error("Invalid transformation name: {}", transformation_name);
    exit(1);
  }
}
