/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "job_bindings.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../system/resource_node.h"
#include "job.h"

void job_bindings(const py::module_& m) {
  py::class_<Job, VirtualNode, std::shared_ptr<Job>>(m, "Job")
      .def(py::init<>())
      .def(py::init<int, const std::string&, const std::string&, SymDim, argumentMap, TensorSizes, std::vector<SymDim>,
                    std::shared_ptr<ResourceNode>, int64_t, int64_t>(),
           py::arg("id"), py::arg("op_name"), py::arg("mapping"), py::arg("width"), py::arg("input_arguments"), py::arg("tensor_sizes"),
           py::arg("dynamic_dims"), py::arg("resource"), py::arg("start_time") = -1, py::arg("end_time") = -1)
      .def("dict", &Job::dict)
      .def("width", py::overload_cast<SymDim>(&Job::width))
      .def("width", py::overload_cast<>(&Job::width, py::const_));

  py::class_<TransferJob, Job, std::shared_ptr<TransferJob>>(m, "TransferJob")
      .def(py::init<int, const std::string&, SymDim, std::vector<std::shared_ptr<InterconnectEdge>>,
                    std::vector<std::shared_ptr<ResourceNode>>, TensorSizes, int64_t, int64_t>())
      .def("dict", &TransferJob::dict);
}
