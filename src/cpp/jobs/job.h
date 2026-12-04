/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file job.h
 * @brief Job node types and latency metadata for scheduled execution.
 *
 * This file defines the Job and TransferJob classes used in the layer job graph,
 * along with the JobLatencies helper struct returned by latency queries.
 *
 * Key components:
 * - JobLatencies: Execution latency and scheduling-offset metadata
 * - Job: Executable layer-job-graph node bound to a resource
 * - TransferJob: Job specialization for interconnect-mediated data movement
 *
 * @see VirtualNode
 * @see ResourceNode
 * @see InterconnectEdge
 */
#ifndef JOB_H
#define JOB_H

#include <ghl/cereal/forward_decl.h>
#include "../layers/layer.h"
#include "../layers/sym_dim.h"
#include "../system/resource_node.h"
#include "../utils/forward_decl/pybind11.h"
#include "../utils/interval.h"
/**
 * @struct JobLatencies
 * @brief Holds latency metadata produced by job latency calculations.
 *
 * This structure encapsulates timing information returned by Job::getLatency()
 * and TransferJob::getLatency(). It separates total execution latency from the
 * offset used to determine when a dependent job may begin.
 *
 * @par Usage
 * Schedulers use these values to assign start times while accounting for
 * pipelined execution behavior.
 *
 * @see Job::getLatency()
 * @see TransferJob::getLatency()
 */
struct JobLatencies {
  latency_t true_job_latency;  ///< Actual execution time for the complete job
  latency_t next_job_offset;   ///< Time offset before next job can start (accounts for pipelining)
  int pipeline_stages;         ///< Number of pipeline stages in the operation
};
/**
 * @class Job
 * @brief Represents an executable node in the layer job graph.
 *
 * Job extends VirtualNode with resource binding and width metadata used by
 * schedulers and runtime execution. Its latency is computed from the bound Op
 * resource and the tensor sizes associated with the node.

 *
 * @see VirtualNode
 * @see TransferJob
 * @see ResourceNode
 */
class Job : public VirtualNode, public std::enable_shared_from_this<Job> {
  SymDim width_ = SymDim(-1);
  std::shared_ptr<ResourceNode> resource_ = nullptr;
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  Job(std::shared_ptr<VirtualNode> virtual_node, SymDim width) : VirtualNode(virtual_node), width_(width) {}
  Job(int id = -1, const std::string& op_name = "none", const std::string& mapping = "none", SymDim width = SymDim(-1),
      const argumentMap& input_arguments = {}, const TensorSizes& tensor_sizes = {{}}, std::vector<SymDim> dynamic_dims = {},
      std::shared_ptr<ResourceNode> resource = nullptr, latency_t start_time = -1, latency_t end_time = -1)
      : VirtualNode(id, op_name, mapping, input_arguments, tensor_sizes, dynamic_dims, start_time, end_time),
        width_(width),
        resource_(resource) {}

  void width(SymDim width) { width_ = width; }
  SymDim width() const { return width_; }

  void set_resource(std::shared_ptr<ResourceNode> resource) { resource_ = resource; }
  std::shared_ptr<ResourceNode> resource() const { return resource_; }

  /**
   * @brief Calculates execution latency metadata for this job.
   *
   * Returns zero latency for jobs whose tensor sizes contain a zero dimension.
   * Otherwise latency is computed from the bound Op resource, and the returned
   * offset is set to the pipeline stage count when nonzero or to the full job
   * latency otherwise.
   *
   * @return JobLatencies containing the true execution latency, dependent-job
   * offset, and pipeline stage count.
   */
  virtual JobLatencies getLatency() const;

  std::shared_ptr<BaseNode> clone() override {
    return std::make_shared<Job>(id(), opName(), mapping(), width_, inputArguments(), tensorSizes(), dynamicDims(), resource_, startTime(),
                                 endTime());
  }
  py::dict dict() override;
  void reset_scheduling_state() override;
};
using JobPtr = std::shared_ptr<Job>;

/**
 * @class TransferJob
 * @brief Represents a job that transfers data across one or more interconnect resources.
 *
 * TransferJob models data movement between source and sink resource nodes using a
 * sequence of InterconnectEdge resources and the traversed ResourceNode path.
 * Latency may be derived from a single interconnect or accumulated across
 * multiple spanning resources.
 *
 * @see Job
 * @see InterconnectEdge
 * @see ResourceNode
 */
class TransferJob : public Job {

  /**
   * @brief Interconnect resources traversed by this transfer.
   */
  std::vector<std::shared_ptr<InterconnectEdge>> interconnect_resources_;

  /**
   * @brief Resource nodes traversed by this transfer, including endpoints.
   */
  std::vector<std::shared_ptr<ResourceNode>> resource_nodes_;

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  TransferJob(int id = -1, const std::string& mapping = "None", SymDim width = SymDim(-1),
              const std::vector<std::shared_ptr<InterconnectEdge>>& interconnect_resources = {},
              const std::vector<std::shared_ptr<ResourceNode>>& resource_nodes = {}, const TensorSizes& tensor_sizes = {{}},
              latency_t start_time = -1, latency_t end_time = -1)
      : Job(id, "aten::alias", mapping, width, {{"self", {"Tensor", false}}}, tensor_sizes, /*dynamic_dims=*/{},
            /*resource=*/nullptr, start_time, end_time),
        interconnect_resources_(interconnect_resources),
        resource_nodes_(resource_nodes) {}

  std::shared_ptr<BaseNode> clone() override {
    auto cloned_job = std::make_shared<TransferJob>(-1, mapping(), width(), interconnect_resources_, resource_nodes_, tensorSizes(),
                                                    startTime(), endTime());
    for (const auto& [name, arg] : inputArguments())
      cloned_job->inputArgument(name, false) = arg;
    return cloned_job;
  }

  /**
   * @brief Returns the source resource node for this transfer.
   * @return Shared pointer to the first resource node in the transfer path.
   */
  std::shared_ptr<ResourceNode> resourceSrc() const { return resource_nodes_[0]; }
  /**
   * @brief Returns the sink resource node for this transfer.
   * @return Shared pointer to the last resource node in the transfer path.
   */
  std::shared_ptr<ResourceNode> resourceSink() const { return resource_nodes_.back(); }
  /**
   * @brief Returns the interconnect resources used by this transfer.
   * @return Const reference to the ordered interconnect-resource list.
   */
  const std::vector<std::shared_ptr<InterconnectEdge>>& interconnectResources() const { return interconnect_resources_; }
  /**
   * @brief Replaces the interconnect resources used by this transfer.
   * @param interconnect_resources Ordered interconnect-resource list to store.
   */
  void interconnectResources(std::vector<std::shared_ptr<InterconnectEdge>> interconnect_resources) {
    interconnect_resources_ = std::move(interconnect_resources);
  }

  /**
   * @brief Returns the transfer encoding derived from source and sink resource paths.
   * @return Concatenation of the source and sink resource paths.
   */
  std::string transferEncoding() const { return resourceSrc()->getResourcePath() + resourceSink()->getResourcePath(); }

  /**
   * @brief Calculates execution latency metadata for this transfer job.
   *
   * Returns zero latency for transfers whose tensor sizes contain a zero dimension.
   * For a single interconnect, latency is taken directly from that interconnect.
   * For multi-interconnect transfers, latency is accumulated across spanning
   * resources until a single latency group remains.
   *
   * @return JobLatencies containing the true execution latency, dependent-job
   * offset, and pipeline stage count.
   * @throws errors::Runtime If the transfer has no interconnect resources.
   * @throws errors::NotImplemented If a multi-interconnect transfer uses pipelined interconnects.
   */
  JobLatencies getLatency() const override;

  /**
   * @brief Returns the minimum interconnect width across this transfer route.
   *
   * This value acts as the bandwidth bottleneck for the transfer.
   *
   * @return Minimum width among the stored interconnect resources.
   */
  int interconnectBandwidth() const;

  py::dict dict() override;
  std::shared_ptr<const TransferJob> shared_from_this() const {
    return std::static_pointer_cast<const TransferJob>(Job::shared_from_this());
  }
  void reset_scheduling_state() override;
};

CEREAL_FWD_FORCE_DYNAMIC_INIT(job)

#endif