/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file insert_transfer_params.cpp
 * @brief Transformation that copies matrix parameters from `dense_layer` jobs
 * onto their transfer jobs.
 *
 * Latency formulas of interconnects (`latency_lambda`) only see the transfer
 * job they time. For the transfers that move the input of a
 * `trace_ops::dense_layer` job to its compute resource, or its result back,
 * this transformation finds the dense job the transfer belongs to and attaches
 * the following input arguments to the transfer:
 * - `mat2`: `info` argument without a value, carrying the shape of the dense
 * job's `mat2` argument;
 * - `L`: `info` argument whose constant value is the dense job's `L` (int);
 * - `residual`: copy of the dense job's `residual` argument, only if the dense
 * job has one.
 *
 * The transformation runs after `insert_transfer_jobs` and after the dense jobs
 * received their `L` argument (see `split_wide_mm_cluster`).
 *
 * @par Arguments (from the pipeline step)
 * - `input_interconnects` (list of str, required, non-empty): transfers on
 * these interconnects deliver the input of a dense job. The dense job is
 * searched downstream, following the first outgoing edge of each vertex.
 * - `output_interconnects` (list of str, required, non-empty): transfers on
 * these interconnects carry the output of a dense job. The dense job is
 * searched upstream, following the first incoming edge of each vertex.
 *
 * An interconnect matches an entry if its name contains the entry as a
 * substring (resource names carry instance and endpoint suffixes).
 *
 * @par Which transfers are processed
 * A transfer is processed if it has exactly one interconnect resource, that
 * resource matches an entry of one of the two lists, and the transfer has no
 * `mat2` argument yet (this is the idempotence marker). All other transfers
 * (other interconnects such as staging, memory or host links, which need no
 * dense-layer parameters) are skipped on purpose. For a processed transfer, a
 * missing dense job, a missing `mat2` or `L` argument on it, an interconnect
 * matching both lists, or a multi-hop transfer that touches a configured
 * interconnect is an error.
 *
 * @par Example
 * @code
 * - apply_transformation:
 *     import: tracesim.trace_bindings
 *     arguments:
 *       - layer_job_graph
 *       - "insert_transfer_params"
 *       - input_interconnects: [p2p_in]
 *       - output_interconnects: [p2p_out]
 * @endcode
 *
 * @see insert_transfer_jobs.cpp
 * @see split_wide_mm_cluster.cpp
 */

#include <algorithm>
#include <boost/algorithm/string/join.hpp>
#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range_core.hpp>
#include <format>
#include <memory>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>

#include "../../../jobs/job.h"
#include "../../../utils/errors.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

namespace b = boost;

namespace {

const std::string DENSE_OP = "trace_ops::dense_layer";
const std::string MAT2 = "mat2";
const std::string LEAF_CONFIG = "L";
const std::string RESIDUAL = "residual";

std::vector<std::string> required_names(const py::kwargs &kwargs,
                                        const char *key) {
  if (!kwargs.contains(key))
    throw errors::Runtime(std::format(
        "insert_transfer_params: missing required argument '{}'", key));
  auto names = kwargs[key].cast<std::vector<std::string>>();
  if (names.empty())
    throw errors::Runtime(std::format(
        "insert_transfer_params: argument '{}' must not be empty", key));
  return names;
}

bool matches_any(const std::string &interconnect_name,
                 const std::vector<std::string> &names) {
  return std::ranges::any_of(names, [&](const std::string &name) {
    return interconnect_name.find(name) != std::string::npos;
  });
}

/// Follows the first edge of each vertex (downstream or upstream) until a dense
/// job is reached.
std::shared_ptr<Job> find_dense_job(LayerJobGraph &graph,
                                    LayerJobGraph::Vertex start,
                                    bool downstream) {
  LayerJobGraph::Vertex vertex = start;
  while (true) {
    if (downstream) {
      if (b::out_degree(vertex, graph.graph()) == 0)
        throw errors::Runtime(
            std::format("insert_transfer_params: no dense_layer job downstream "
                        "of the transfer at vertex {}",
                        start));
      vertex =
          b::target(*b::out_edges(vertex, graph.graph()).first, graph.graph());
    } else {
      if (b::in_degree(vertex, graph.graph()) == 0)
        throw errors::Runtime(
            std::format("insert_transfer_params: no dense_layer job upstream "
                        "of the transfer at vertex {}",
                        start));
      vertex =
          b::source(*b::in_edges(vertex, graph.graph()).first, graph.graph());
    }
    if (auto job = std::dynamic_pointer_cast<Job>(graph[vertex]);
        job && job->opName() == DENSE_OP)
      return job;
  }
}

transformationFunctionSignature insert_transfer_params = [](const py::kwargs
                                                                &kwargs) {
  LayerJobGraph &graph = kwargs["layer_job_graph"].cast<LayerJobGraph &>();
  const std::vector<std::string> input_interconnects =
      required_names(kwargs, "input_interconnects");
  const std::vector<std::string> output_interconnects =
      required_names(kwargs, "output_interconnects");

  bool matched_input = false;
  bool matched_output = false;

  for (auto vertex : b::make_iterator_range(b::vertices(graph.graph()))) {
    auto transfer = std::dynamic_pointer_cast<TransferJob>(graph[vertex]);
    if (!transfer)
      continue;

    const auto &interconnects = transfer->interconnectResources();
    const bool any_input =
        std::ranges::any_of(interconnects, [&](const auto &ic) {
          return matches_any(ic->name(), input_interconnects);
        });
    const bool any_output =
        std::ranges::any_of(interconnects, [&](const auto &ic) {
          return matches_any(ic->name(), output_interconnects);
        });

    if (any_input)
      matched_input = true;
    if (any_output)
      matched_output = true;

    // Match by interconnect name before skip so re-runs on already-annotated
    // graphs do not throw.
    if (transfer->containsInputArgument(MAT2))
      continue;

    if (!any_input && !any_output)
      continue;
    if (interconnects.size() != 1)
      throw errors::Runtime(std::format(
          "insert_transfer_params: transfer {} has {} interconnects, expected "
          "exactly 1 on a configured interconnect",
          transfer->id(), interconnects.size()));
    if (any_input && any_output)
      throw errors::Runtime(
          std::format("insert_transfer_params: interconnect '{}' of transfer "
                      "{} matches both input and output lists",
                      interconnects[0]->name(), transfer->id()));

    auto dense = find_dense_job(graph, vertex, /*downstream=*/any_input);
    for (const std::string *required : {&MAT2, &LEAF_CONFIG})
      if (!dense->containsInputArgument(*required))
        throw errors::Runtime(
            std::format("insert_transfer_params: dense job {} of transfer {} "
                        "has no '{}' argument",
                        dense->id(), transfer->id(), *required));

    transfer->inputArgument(MAT2, false) =
        argument("info", true, py::none(), dense->inputArgument(MAT2).shape());
    transfer->inputArgument(LEAF_CONFIG, false) =
        argument("info", true,
                 py::int_(dense->inputArgument(LEAF_CONFIG).constantValue()));
    if (dense->containsInputArgument(RESIDUAL))
      transfer->inputArgument(RESIDUAL, false) = dense->inputArgument(RESIDUAL);
  }

  if (!matched_input) {
    auto joined = boost::algorithm::join(input_interconnects, ",");
    throw errors::Runtime(std::format(
        "insert_transfer_params: no transfers matched input_interconnects [{}]",
        joined));
  }
  if (!matched_output) {
    auto joined = boost::algorithm::join(output_interconnects, ",");
    throw errors::Runtime(std::format("insert_transfer_params: no transfers "
                                      "matched output_interconnects [{}]",
                                      joined));
  }
};

REGISTER_TRANSFORMATION("insert_transfer_params", insert_transfer_params)

} // namespace
