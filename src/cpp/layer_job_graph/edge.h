/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file edge.h
 * @brief Job graph edge types for dependency tracking.
 *
 * This file defines edge types used in the layer job graph to represent
 * dependencies between jobs. These edges control execution order and
 * data flow during scheduling and execution.
 *
 * Key classes:
 * - Dependency: Represents data and scheduling dependencies between jobs
 * - AntiDependency: Represents write-after-read dependencies
 *
 * @see ghl::PrimitiveEdge
 */

#ifndef EDGE_H
#define EDGE_H

#include <ghl/cereal/forward_decl.h>
#include "../utils/forward_decl/edge_types.h"

/**
 * @class Dependency
 * @brief Represents a dependency edge between jobs in the layer job graph.
 *
 * Dependency edges encode both data dependencies (producer-consumer relationships)
 * and scheduling dependencies (execution order constraints). Each dependency can
 * be tagged with an argument identifier and classified by scheduling type.
 *
 * Data dependencies ensure that a consumer job waits for its producer to complete
 * before accessing the data. Scheduling dependencies enforce execution order
 * without necessarily implying data transfer.
 *
 * @par Scheduling Dependency Types
 * - ATOMIC: Jobs must execute atomically without interleaving
 * - SYNCHRONOUS: Jobs must execute in strict order
 * - UNSPECIFIED: Default scheduling behavior
 *
 * @see AntiDependency
 * @see SchedulingDependencyType
 */
class Dependency : public ghl::PrimitiveEdge {
  std::string argument_tag_;
  bool data_dependency_;
  SchedulingDependencyType scheduling_dependency_type_;
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs a Dependency edge.
   *
   * @param id Edge identifier (default: -1 for unassigned)
   * @param argument_tag Tag identifying the argument/tensor this dependency represents
   * @param data_dependency True if this is a data dependency (default: true)
   * @param scheduling_dependency_type Type of scheduling constraint (default: UNSPECIFIED)
   */
  explicit Dependency(int id = -1, std::string const& argument_tag = "", bool data_dependency = true,
                      SchedulingDependencyType scheduling_dependency_type = SchedulingDependencyType::UNSPECIFIED)
      : PrimitiveEdge(id),
        data_dependency_(data_dependency),
        scheduling_dependency_type_(scheduling_dependency_type),
        argument_tag_(argument_tag) {};

  /**
   * @brief Checks if this dependency represents a data dependency.
   *
   * @return True if data must be transferred, false for scheduling-only dependencies
   */
  bool hasDataDependency() const { return data_dependency_; }

  /**
   * @brief Gets the scheduling dependency type.
   *
   * @return The scheduling constraint type (ATOMIC, SYNCHRONOUS, or UNSPECIFIED)
   */
  SchedulingDependencyType schedulingDependencyType() const { return scheduling_dependency_type_; }

  /**
   * @brief Sets the scheduling dependency type.
   *
   * @param type The scheduling constraint type to set
   */
  void schedulingDependencyType(SchedulingDependencyType type) { scheduling_dependency_type_ = type; };

  /**
   * @brief Gets the argument tag identifying this dependency.
   *
   * @return The argument/tensor tag string
   */
  const std::string& argumentTag() const { return argument_tag_; };

  /**
   * @brief Sets the argument tag for this dependency.
   *
   * @param argument_tag The argument/tensor tag to set
   */
  void argumentTag(std::string_view argument_tag) { argument_tag_ = argument_tag; };

  /**
   * @brief Creates a deep copy of this dependency edge.
   *
   * @return Shared pointer to a new Dependency with the same properties
   */
  std::shared_ptr<PrimitiveEdge> clone() override {
    return std::make_shared<Dependency>(id(), argument_tag_, data_dependency_, scheduling_dependency_type_);
  }
};

/// Shared pointer type for Dependency edges
using DependencyEdgePtr = std::shared_ptr<Dependency>;

/**
 * @class AntiDependency
 * @brief Represents a write-after-read (WAR) dependency between jobs.
 *
 * AntiDependency edges enforce ordering constraints to prevent write-after-read
 * hazards in the job graph. These edges ensure that a job writing to a resource
 * does not execute until all jobs reading from that resource have completed.
 *
 * Unlike regular Dependency edges, AntiDependency edges do not represent data
 * flow but rather resource access ordering constraints.
 *
 * @par Note
 * This class is not currently used in the codebase.
 *
 * @see Dependency
 */
class AntiDependency : public ghl::PrimitiveEdge {
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

 public:
  /**
   * @brief Constructs an AntiDependency edge.
   *
   * @param id Edge identifier (default: -1 for unassigned)
   */
  explicit AntiDependency(int id = -1) : PrimitiveEdge(id) {}

  /**
   * @brief Creates a deep copy of this anti-dependency edge.
   *
   * @return Shared pointer to a new AntiDependency with the same ID
   */
  std::shared_ptr<ghl::PrimitiveEdge> clone() override { return std::make_shared<AntiDependency>(id()); }
};

CEREAL_FWD_FORCE_DYNAMIC_INIT(edge)

#endif  // EDGE_H
