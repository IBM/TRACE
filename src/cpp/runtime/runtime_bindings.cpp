/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "runtime_bindings.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../utils/latency_bindings.h"
#include "BareBonesScheduler.h"
#include "ConflictAwareScheduler.h"
#include "PerformanceLogger.h"
#include "SchedulingEdgesScheduler.h"

void scheduler_bindings(const py::module_& m) {

  py::class_<BareBonesScheduler, std::shared_ptr<BareBonesScheduler>>(m, "BareBonesScheduler")
      .def(py::init<const BaseLayerJobGraphType&>(), py::arg("graph"))
      .def("schedule", &BareBonesScheduler::schedule)
      .def("schedule_restricted", &BareBonesScheduler::schedule_restricted)
      .def("reset_scheduling_states", &BareBonesScheduler::reset_scheduling_states);
  py::class_<ConflictAwareScheduler, BareBonesScheduler, std::shared_ptr<ConflictAwareScheduler>>(m, "ConflictAwareScheduler")
      .def(py::init<const BaseLayerJobGraphType&>(), py::arg("graph"))
      .def("schedule", &ConflictAwareScheduler::schedule)
      .def("schedule_restricted", &ConflictAwareScheduler::schedule_restricted)
      .def("reset_scheduling_states", &ConflictAwareScheduler::reset_scheduling_states);
  py::class_<SchedulingEdgesScheduler, ConflictAwareScheduler, std::shared_ptr<SchedulingEdgesScheduler>>(m, "SchedulingEdgesScheduler")
      .def(py::init<const BaseLayerJobGraphType&>(), py::arg("graph"))
      .def("schedule", &SchedulingEdgesScheduler::schedule)
      .def("schedule_restricted", &SchedulingEdgesScheduler::schedule_restricted)
      .def("reset_scheduling_states", &SchedulingEdgesScheduler::reset_scheduling_states);
  py::class_<PerformanceLogger, std::shared_ptr<PerformanceLogger>>(m, "PerformanceLogger")
      .def(py::init<std::shared_ptr<LayerJobGraph>>(), py::arg("graph"))
      .def("run", &PerformanceLogger::run, py::arg("path"), py::arg("concat_active_time"));
}