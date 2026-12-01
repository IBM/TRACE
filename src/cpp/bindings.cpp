/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11_log.h>
#include <spdlog/spdlog.h>
#include <boost/algorithm/string.hpp>
#include "aten/aten_bindings.h"
#include "boost/algorithm/string/case_conv.hpp"
#include "jobs/job_bindings.h"
#include "layer_job_graph/iso_trans/iso_trans_bindings.h"
#include "layer_job_graph/layer_job_graph_bindings.h"
#include "layers/layer_bindings.h"
#include "pybind11/detail/common.h"
#include "runtime/runtime_bindings.h"
#include "spdlog/common.h"
#include "system/system_bindings.h"
#include "utils/latency_bindings.h"

static void void_bindings(py::module& m) {

  m.def("set_log_level", [](const std::string& level) {
    std::string str = boost::algorithm::to_lower_copy(level);
    auto converted = spdlog::level::from_str(str);
    if (converted == spdlog::level::off && str != "off")
      assert(false && "Level name unknown");
    spdlog::set_level(converted);
  });

  spdlog::set_level(spdlog::level::info);
  pybind11_log::init_st("pybind11_log");
}

PYBIND11_MODULE(trace_bindings, m) {
  py::module_::import("tracesim.ghl_bindings");
  void_bindings(m);
  aten_bindings(m);
  layer_bindings(m);
  edge_bindings(m);
  job_bindings(m);
  layer_job_graph_bindings(m);
  iso_trans_bindings(m);
  implementor_bindings(m);
  interconnect_edge_bindings(m);
  resource_node_bindings(m);
  op_bindings(m);
  scheduler_bindings(m);
  system_bindings(m);
  resource_manager_bindings(m);
}