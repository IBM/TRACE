/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file insert_attention_kv_dependencies.cpp
 * @brief Transformation that adds scheduling dependencies between the K/V
 * transfers of attention jobs.
 *
 * This file implements the insert_attention_kv_dependencies transformation,
 * which is meant to run after insert_transfer_jobs. For each attention job
 * (`trace_ops::attention` or `trace_ops::attention_2`) it finds the producers
 * of the key (K) and value (V) inputs (typically the transfer jobs inserted by
 * insert_transfer_jobs), and then:
 * - relaxes the K -> attention edge to an UNSPECIFIED scheduling dependency;
 * - if K and V are different vertices, adds an ATOMIC edge K -> V (tag
 * "atomic"), so V starts exactly when K ends;
 * - if K and V are different vertices and the attention job is not the first
 * one, adds an UNSPECIFIED edge (tag "load") from the previous attention job to
 * K, so the K transfer of a layer cannot start before the attention of the
 *   previous layer has finished.
 * The attention job is then marked with the `processed` argument, so running
 * the transformation again skips it.
 *
 * @par Assumptions
 * - K and V are identified by the edge tags `arg5_1` and `arg11_1`. The
 * transformation throws `errors::Runtime` if an attention job lacks an inbound
 * edge with either tag.
 * - "Previous attention job" means the attention job with the next lower vertex
 * ID. Vertex IDs follow a topological order after insert_transfer_jobs, which
 * ends with LayerJobGraph::topological_sort_longest_path(). Running this
 *   transformation on a graph whose vertex IDs are not topologically ordered
 * gives the wrong predecessor.
 * - The transformation does not check that K and V come from different
 * memories.
 */

#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range_core.hpp>
#include <memory>
#include <spdlog/spdlog.h>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../../../jobs/job.h"
#include "../../edge.h"
#include "../../layer_job_graph.h"
#include "register_transformation.h"

namespace b = boost;

namespace {

constexpr std::string_view K_TAG = "arg5_1";
constexpr std::string_view V_TAG = "arg11_1";

transformationFunctionSignature insert_attention_kv_dependencies =
    [](const py::kwargs &kwargs) {
      LayerJobGraph &graph = kwargs["layer_job_graph"].cast<LayerJobGraph &>();

      // 1. Gather all attention jobs in the graph
      std::vector<LayerJobGraph::Vertex> attention_jobs;
      for (auto vx : b::make_iterator_range(b::vertices(graph.graph()))) {
        if (auto job = std::dynamic_pointer_cast<Job>(graph[vx])) {
          if (!std::dynamic_pointer_cast<TransferJob>(job)) {
            if (job->opName() == "trace_ops::attention" ||
                job->opName() == "trace_ops::attention_2") {
              attention_jobs.push_back(vx);
            }
          }
        }
      }

      // Sort the attention jobs by vertex ID (a topological order, see the file
      // documentation)
      std::sort(attention_jobs.begin(), attention_jobs.end());

      // Create a fast lookup map for attention job indices in the sequence
      std::unordered_map<LayerJobGraph::Vertex, size_t> attention_indices;
      for (size_t i = 0; i < attention_jobs.size(); ++i) {
        attention_indices[attention_jobs[i]] = i;
      }

      bool modified = false;

      for (auto vertex : attention_jobs) {
        auto attention_job = std::dynamic_pointer_cast<Job>(graph[vertex]);
        if (!attention_job)
          continue;

        // Idempotence check
        if (attention_job->containsInputArgument("processed")) {
          continue;
        }

        LayerJobGraph::Vertex k = (LayerJobGraph::Vertex)-1;
        LayerJobGraph::Vertex v = (LayerJobGraph::Vertex)-1;
        bool found_k = false;
        bool found_v = false;

        // Scan inbound edges of the attention job to find K and V transfers
        for (auto e :
             b::make_iterator_range(b::in_edges(vertex, graph.graph()))) {
          auto edge = std::dynamic_pointer_cast<Dependency>(graph[e]);
          if (edge) {
            if (edge->argumentTag() == K_TAG) {
              k = b::source(e, graph.graph());
              found_k = true;
              // Set K->attention scheduling dependency to UNSPECIFIED (relaxed
              // constraint)
              edge->schedulingDependencyType(
                  SchedulingDependencyType::UNSPECIFIED);
            } else if (edge->argumentTag() == V_TAG) {
              v = b::source(e, graph.graph());
              found_v = true;
            }
          }
        }

        // Both tags must exist; there is no fallback
        if (!found_k || k == (LayerJobGraph::Vertex)-1) {
          throw errors::Runtime(
              std::format("Attention job (ID: {}, Op: {}) is missing an "
                          "inbound edge tagged '{}'",
                          attention_job->id(), attention_job->opName(), K_TAG));
        }
        if (!found_v || v == (LayerJobGraph::Vertex)-1) {
          throw errors::Runtime(
              std::format("Attention job (ID: {}, Op: {}) is missing an "
                          "inbound edge tagged '{}'",
                          attention_job->id(), attention_job->opName(), V_TAG));
        }

        // If K and V are different, add serialization and load constraints
        if (k != v) {
          // Add K->V ATOMIC edge: SchedulingDependencyType::ATOMIC, tag
          // "atomic", no data dependency
          b::add_edge(
              k, v,
              std::make_shared<Dependency>(-1, "atomic", false,
                                           SchedulingDependencyType::ATOMIC),
              graph.graph());

          // Add "load" UNSPECIFIED edge from the previous layer's attention job
          // to current layer's K transfer
          size_t idx = attention_indices[vertex];
          if (idx > 0) {
            LayerJobGraph::Vertex last_attention = attention_jobs[idx - 1];
            b::add_edge(
                last_attention, k,
                std::make_shared<Dependency>(
                    -1, "load", false, SchedulingDependencyType::UNSPECIFIED),
                graph.graph());
          }
        }

        // Mark as processed to prevent infinite isomorphism matching or
        // re-processing
        attention_job->inputArgument("processed", false) =
            argument("info", true);
        modified = true;
      }

      if (modified) {
        graph.topological_sort_longest_path();
      }
    };

REGISTER_TRANSFORMATION("insert_attention_kv_dependencies",
                        insert_attention_kv_dependencies)

} // namespace
