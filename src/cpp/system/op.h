/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file op.h
 * @brief Hardware operation unit definitions and characteristics.
 *
 * This file defines the Op class which represents a hardware unit capable of
 * executing specific operations. Ops are the fundamental building blocks of
 * the hardware system, defining computational resources with their performance
 * and energy characteristics.
 *
 * @see StatefulResourceNode
 * @see ResourceNode
 */
#ifndef SYSTEM_OP_H
#define SYSTEM_OP_H

#include <map>
#include "../jobs/job.h"
#include "../utils/interval.h"
#include "resource_node.h"
namespace py = pybind11;

/**
 * @class Op
 * @brief Represents a hardware operation unit with performance characteristics.
 *
 * Op extends StatefulResourceNode to represent a concrete hardware unit that can
 * execute operations. Each Op has specific characteristics including data width,
 * pipeline configuration, energy consumption, and operational constraints.
 *
 * Ops are defined in the system YAML and instantiated during system construction.
 * They serve as the execution targets for jobs during the mapping and placement
 * phases of compilation.
 *
 * @par Key Characteristics
 * - **Width**: Data path width in bits
 * - **Pipeline**: Number of stages and per-stage latency
 * - **Energy**: Static and dynamic energy consumption
 * - **Constraints**: Stationary, staging, and gating properties
 *
 * @see StatefulResourceNode
 * @see Job
 * @see System
 */
class Op : public StatefulResourceNode {

  int width_ = -1;                   ///< Data width in bits
  int pipeline_stages_ = -1;         ///< Number of pipeline stages
  latency_t pipeline_latency_ = -1;  ///< Latency per pipeline stage
  float static_energy_ = 0.0;        ///< Static energy consumption
  float dynamic_energy_ = 0.0;       ///< Dynamic energy per operation
  float area_ = 0.0;                 ///< Physical area
  bool stationary_ = false;          ///< Whether weights/data are stationary
  bool staging_ = false;             ///< Whether operation requires full input staging
  bool gatable_ = false;             ///< Whether operation can be power gated

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs an Op with specified characteristics.
   *
   * @param id Unique identifier for this operation.
   * @param name Human-readable name.
   * @param type Operation type (e.g., "add", "vmm", "relu").
   * @param width Data width in bits.
   * @param pipeline_stages Number of pipeline stages.
   * @param base_latency Base execution latency in cycles.
   * @param pipeline_latency Latency per pipeline stage.
   * @param latency_lambda Optional Python lambda for dynamic latency calculation.
   * @param static_energy Static energy consumption.
   * @param dynamic_energy Dynamic energy per operation.
   * @param area Physical area.
   * @param stationary Whether weights/data are stationary (for analog ops).
   * @param staging Whether operation requires full input before executing.
   * @param gatable Whether operation can be power gated.
   */
  Op(int id = INT_MIN, const std::string& name = "", const std::string& type = "", int width = -1, int pipeline_stages = -1,
     latency_t base_latency = -1, latency_t pipeline_latency = -1, const std::string& latency_lambda = "", float static_energy = 0.,
     float dynamic_energy = 0., float area = 0., bool stationary = false, bool staging = false, bool gatable = false)
      : StatefulResourceNode(name, type, base_latency, latency_lambda),
        width_(width),
        pipeline_stages_(pipeline_stages),
        pipeline_latency_(pipeline_latency),
        static_energy_(static_energy),
        dynamic_energy_(dynamic_energy),
        area_(area),
        stationary_(stationary),
        staging_(staging),
        gatable_(gatable) {
    this->id(id);
  }

  /**
   * @brief Creates a clone of this Op with a new name.
   *
   * @param new_name Name for the cloned operation.
   * @return Shared pointer to the cloned Op.
   */
  std::shared_ptr<Op> cloneResource(const std::string& new_name) const {
    return std::make_shared<Op>(id(), new_name, type(), width_, pipeline_stages_, baseLatency(), pipeline_latency_, latencyLambda(),
                                static_energy_, dynamic_energy_, area_, stationary_, staging_, gatable_);
  }

  /**
   * @brief Gets the data width in bits.
   * @return Data width.
   */
  int width() const { return width_; }

  /**
   * @brief Gets the number of pipeline stages.
   * @return Number of pipeline stages.
   */
  int pipelineStages() const { return pipeline_stages_; }

  /**
   * @brief Sets the number of pipeline stages.
   * @param pipeline_stages New number of pipeline stages.
   */
  void pipelineStages(int pipeline_stages) { pipeline_stages_ = pipeline_stages; }

  /**
   * @brief Gets the static energy consumption.
   * @return Static energy.
   */
  float staticEnergy() const { return static_energy_; }

  /**
   * @brief Gets the dynamic energy per operation.
   * @return Dynamic energy.
   */
  float dynamicEnergy() const { return dynamic_energy_; }

  /**
   * @brief Gets the physical area.
   * @return Area.
   */
  float area() const { return area_; }

  /**
   * @brief Checks if this is a stationary operation.
   *
   * Stationary operations keep weights or data fixed (e.g., analog in-memory computing).
   *
   * @return True if stationary.
   */
  bool stationary() const { return stationary_; }

  /**
   * @brief Checks if this operation requires input staging.
   *
   * Staging operations must receive all input data before beginning execution.
   *
   * @return True if staging is required.
   */
  bool staging() const { return staging_; }

  /**
   * @brief Checks if this operation can be power gated.
   *
   * Power gating capability is reported in performance logs but does not currently
   * affect energy calculations during scheduling.
   *
   * @return True if gatable.
   */
  bool gatable() const { return gatable_; }

  /**
   * @brief Verifies the operation configuration.
   *
   * Checks that width > 0, pipeline_stages > 0, and energy values >= 0.
   * Also verifies base_latency >= 0 via StatefulResourceNode::verify().
   *
   * @throws errors::Runtime If configuration is invalid.
   */
  void verify() const final;
};

CEREAL_FWD_FORCE_DYNAMIC_INIT(op)

#endif