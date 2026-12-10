/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file runtime_bindings.h
 * @brief Python bindings for runtime schedulers and performance logging.
 *
 * This file declares the binding function that exposes TRACE runtime components
 * to Python via pybind11. It provides Python access to all scheduler implementations
 * (BareBonesScheduler, ConflictAwareScheduler, SchedulingEdgesScheduler) and the
 * PerformanceLogger for analyzing scheduled execution.
 *
 * The bindings enable Python code to:
 * - Create and configure schedulers for layer job graphs
 * - Schedule jobs with different algorithms and resource constraints
 * - Reset scheduling state for re-scheduling
 * - Generate performance reports in YAML format
 *
 * @par Exposed Classes
 * - **BareBonesScheduler**: Simple priority queue-based scheduler (no resource conflicts)
 * - **ConflictAwareScheduler**: Resource-aware scheduler preventing hardware conflicts
 * - **SchedulingEdgesScheduler**: Advanced scheduler with atomic/synchronous dependencies
 * - **PerformanceLogger**: Collects and exports resource utilization metrics
 *
 * @par Usage from Python
 * @code{.py}
 * from tracesim._trace_cpp import BareBonesScheduler, PerformanceLogger
 *
 * # Create and run scheduler
 * scheduler = BareBonesScheduler(layer_job_graph.get_base_graph())
 * total_latency = scheduler.schedule()
 *
 * # Generate performance report
 * logger = PerformanceLogger(layer_job_graph)
 * logger.run("performance.yaml", concat_active_time=True)
 * @endcode
 *
 * @see BareBonesScheduler
 * @see ConflictAwareScheduler
 * @see SchedulingEdgesScheduler
 * @see PerformanceLogger
 */

#ifndef RUNTIME_BINDINGS_H
#define RUNTIME_BINDINGS_H

#include "../utils/forward_decl/pybind11.h"

/**
 * @brief Registers runtime scheduler and performance logger bindings with pybind11.
 *
 * This function creates Python bindings for all scheduler classes and the
 * PerformanceLogger, exposing their constructors and public methods to Python.
 * It is called during module initialization to make runtime components available
 * in the Python tracesim._trace_cpp module.
 *
 * @param m The pybind11 module to register bindings with
 *
 * @par Bound Classes and Methods
 * **BareBonesScheduler**:
 * - Constructor: `__init__(graph: BaseLayerJobGraphType)`
 * - `schedule() -> latency_t`: Schedule all jobs
 * - `schedule_restricted(model_prefix: set[str]) -> latency_t`: Schedule subset
 * - `reset_scheduling_states() -> None`: Clear scheduling state
 *
 * **ConflictAwareScheduler** (inherits from BareBonesScheduler):
 * - Same interface as BareBonesScheduler
 * - Adds resource conflict avoidance
 *
 * **SchedulingEdgesScheduler** (inherits from ConflictAwareScheduler):
 * - Same interface as ConflictAwareScheduler
 * - Adds atomic/synchronous dependency support and channel management
 *
 * **PerformanceLogger**:
 * - Constructor: `__init__(graph: LayerJobGraph)`
 * - `run(path: str, concat_active_time: bool) -> None`: Generate YAML report
 *
 * @note This function is called automatically during module initialization
 * @note All schedulers require a scheduled LayerJobGraph for PerformanceLogger
 *
 * @see BareBonesScheduler
 * @see ConflictAwareScheduler
 * @see SchedulingEdgesScheduler
 * @see PerformanceLogger
 */
void scheduler_bindings(const py::module_& m);

#endif
