/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file optimize_transfer_jobs.cpp
 * @brief Outdated isomorphism
 *
 * This isomorphism is outdated. Refer to other isomorphisms for guidance on how to write them.
 * @see register_isomorphism.h
 * @see apply_isomorphism.h
 */
#include <boost/graph/breadth_first_search.hpp>
#include "../../../jobs/job.h"
#include "../../../layers/layer.h"
#include "../../../system/edge.h"
#include "../../../system/resource_node.h"
#include "../../../system/system.h"
#include "../../../utils/errors.h"
#include "../../layer_job_graph.h"
#include "../../placement.h"
#include "common/vertex_comp_functions.h"
#include "register_isomorphism.h"

/**
 * @brief Isomorphism to optimize transfer job routes
 * This isomorphism does not change the structure of the layer job graph (it is an inplace update)
 */
class OptimizeTransferJobsIsomorphism : public IsomorphismType {

  using SourceSinkPair = std::pair<SystemVertex, SystemVertex>;
  /**
   * @brief Map from a transfer job to its source sink pair
   */
  std::map<VertexDescriptor, SourceSinkPair> plans_;

  /**
   * @brief Map from a transfer job to its optimized route, which is a vector of interconnects
   */
  std::map<VertexDescriptor, std::vector<std::shared_ptr<InterconnectEdge>>> optimized_plans_;

  /**
   * @brief The method of optimization
   */
  std::string method_;
  std::string yaml_path_;

  /**
   * @brief System object to obtain system graph
   */
  const System& system_;

  /**
   * @brief Indicates that transfer jobs are already optimized and optimization should not run again
   */
  bool transfer_jobs_optimized_ = false;

 public:
  OptimizeTransferJobsIsomorphism(const BaseLayerJobGraphType& input_graph, const std::string& method, const std::string& yaml_path,
                                  const System& system)
      : IsomorphismType(input_graph), method_(method), yaml_path_(yaml_path), system_(system) {};

  /**
   * @brief Comparison succeeds if the job type is TransferJob
   */
  VertexCompFunction vertex_comp_function() {
    return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const VertexDescriptor v1, const VertexDescriptor v2) {
      return is_vertex_type<TransferJob>()(G1, G2, v1, v2);
    };
  }

  BaseLayerJobGraphType construct_desired_graph(const BaseLayerJobGraphType& input_graph, IsoMap& isomorphism) {
    throw errors::NotImplemented("Optimizing transfer job is an inplace transformation");
  }

  /**
   * @brief Extracts the transfer jobs from layer job graph and invokes run_optimization to optimize transfer jobs
   */
  std::vector<IsoMap> discover(BaseLayerJobGraphType& sg, const BaseLayerJobGraphType& g, bool first, bool nonoverlapping, bool use_vf3,
                               IsIsomorphismValidFunction is_isomorphism_valid_, SpecializeIsoFunction specialize_isomorphism_) {

    std::vector<IsoMap> isomorphisms;
    if (!transfer_jobs_optimized_) {
      isomorphisms = IsomorphismType::discover(sg, g, first, nonoverlapping, use_vf3, is_isomorphism_valid_, specialize_isomorphism_);

      for (const auto& isomorphism : isomorphisms) {
        VertexDescriptor v = isomorphism.at(0)[0];
        auto job = std::dynamic_pointer_cast<TransferJob>(g[v]);
        auto source_id = get_vertex_by_path(job->resourceSrc()->getResourcePath(), system_.graph()->graph());
        auto target_id = get_vertex_by_path(job->resourceSink()->getResourcePath(), system_.graph()->graph());
        plans_[v] = std::make_pair(source_id, target_id);
      }
      // optimization fills up optimized_plans
      run_optimization(g);
      transfer_jobs_optimized_ = true;
    }
    return isomorphisms;
  }

  InPlaceUpdateFunction inplace_update_function() {
    return [](BaseLayerJobGraphType& graph, const BaseLayerJobGraphType& iso_graph, const IsoMap& isomorphism) {
      return;
    };
  }

  void run_optimization(const BaseLayerJobGraphType& g) {
    std::vector<SystemVertex> vertex_path;
    if (method_ == "min_hop") {
      for (const auto& [job_id, source_sink] : plans_) {
        vertex_path = get_min_hop_path(source_sink.first, source_sink.second, system_.graph()->graph());
        std::vector<std::shared_ptr<InterconnectEdge>> edges = get_interconnects_by_path(vertex_path, system_.graph()->graph());
        optimized_plans_[job_id] = edges;
      }
    } else if (method_ == "min_latency") {
      throw errors::NotImplemented("Min latency routing optimization not implemented");
    } else {
      throw errors::NotImplemented("Given transfer job optimization method not implemented");
    }

    // update the routes in the job graph
    for (auto& [job_id, optimized_edges] : optimized_plans_) {
      auto job = std::dynamic_pointer_cast<TransferJob>(g[job_id]);
      job->interconnectResources(optimized_edges);
    }
    write_optimized_transfer_jobs();
  }

  /**
   * @brief Extracts the vector of interconnects from a path
   * @param path vector of system graph nodes
   * @param g system graph
   */
  std::vector<std::shared_ptr<InterconnectEdge>> get_interconnects_by_path(const std::vector<SystemVertex>& path,
                                                                           const ResourceExtendedSubGraph::GraphType& g) {
    std::vector<std::shared_ptr<InterconnectEdge>> interconnects;
    interconnects.reserve(path.size() > 0 ? path.size() - 1 : 0);
    for (std::size_t i = 0; i + 1 < path.size(); i++) {
      auto [edge, edge_exists] = b::edge(path[i], path[i + 1], g);
      auto interconnect = std::dynamic_pointer_cast<InterconnectEdge>(g[edge]);
      auto prev_resource = std::dynamic_pointer_cast<ResourceNode>(g[path[i]]);
      auto next_resource = std::dynamic_pointer_cast<ResourceNode>(g[path[i + 1]]);
      interconnect->prev_resource(prev_resource);
      interconnect->next_resource(next_resource);
      interconnects.push_back(interconnect);
    }
    return interconnects;
  }

  void write_optimized_transfer_jobs() {
    std::ostringstream out;
    spdlog::debug("Optimized transfer jobs writing");
    for (auto& [job_id, edges] : optimized_plans_) {
      out << job_id << ":\n";
      for (auto& edge : edges) {
        out << "- " << edge->to_string() << "\n";
      }
    }

    std::ofstream fout(yaml_path_);
    fout << out.str();
    return;
  }
};

namespace optimize_transfer_jobs_register {
std::shared_ptr<OptimizeTransferJobsIsomorphism> optimize_transfer_jobs_isomorphism(const std::string& method, const std::string& yaml_path,
                                                                                    const System& system) {
  BaseLayerJobGraphType input_graph;
  auto job = std::make_shared<ghl::BaseNode>(0);
  b::add_vertex(job, input_graph);
  return std::make_shared<OptimizeTransferJobsIsomorphism>(input_graph, method, yaml_path, system);
}

isoFunctionSignature ret_isomorphism = [](const py::kwargs& kwargs) {
  return optimize_transfer_jobs_isomorphism(kwargs["method"].cast<std::string>(), kwargs["yaml_path"].cast<std::string>(),
                                            kwargs["system"].cast<System&>());
};

REGISTER_ISOMORPHISM("optimize_transfer_jobs")
}  // namespace optimize_transfer_jobs_register