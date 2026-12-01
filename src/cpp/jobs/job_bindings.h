/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file job_bindings.h
 * @brief Python bindings for Job and TransferJob classes.
 *
 * This file declares the pybind11 binding function that exposes Job and
 * TransferJob classes to Python. The bindings enable Python code to create
 * and manipulate job nodes in the layer job graph.
 *
 * The bindings are registered in the main TRACE Python module during
 * initialization, making Job and TransferJob accessible from Python as
 * `tracesim.trace_bindings.Job` and `tracesim.trace_bindings.TransferJob`.
 *
 * @see job.h
 * @see Job
 * @see TransferJob
 */

#ifndef JOB_BINDINGS_H
#define JOB_BINDINGS_H
#include "../utils/forward_decl/pybind11.h"

/**
 * @brief Registers Job and TransferJob classes as Python bindings.
 *
 * This function creates pybind11 bindings for the Job and TransferJob classes,
 * exposing them to Python code. It is called during TRACE module initialization
 * to register the following classes and their methods:
 * - Job: Executable node with resource binding
 * - TransferJob: Data movement job across interconnects
 *
 * @param m The pybind11 module to register bindings in (typically trace_bindings)
 *
 * @par Registered Classes
 * After calling this function, the following are available in Python:
 * - `tracesim.trace_bindings.Job`: Job class with constructors and methods
 *   - `__init__()`: Default constructor
 *   - `__init__(id, op_name, mapping, width, ...)`: Full constructor
 *   - `dict()`: Export job metadata as Python dictionary
 *   - `width()`: Get/set job width
 * - `tracesim.trace_bindings.TransferJob`: TransferJob class with constructors and methods
 *   - `__init__(id, mapping, width, interconnects, ...)`: Constructor
 *   - `dict()`: Export transfer job metadata as Python dictionary
 *
 * @par Example Usage (from Python)
 * @code{.py}
 * import tracesim.trace_bindings as traceb
 *
 * # Create a job
 * job = traceb.Job(
 *     id=0,
 *     op_name="aten::add",
 *     mapping="add_0",
 *     width=32,
 *     input_arguments={},
 *     tensor_sizes=[[10, 20]],
 *     dynamic_dims=[],
 *     resource=resource_node
 * )
 *
 * # Get job metadata
 * metadata = job.dict()
 * print(f"Job latency: {metadata['latency']}")
 *
 * # Create a transfer job
 * transfer = traceb.TransferJob(
 *     id=1,
 *     mapping="transfer_0",
 *     width=64,
 *     interconnect_resources=[edge1, edge2],
 *     resource_nodes=[src, intermediate, sink],
 *     tensor_sizes=[[100, 200]]
 * )
 * @endcode
 *
 * @note This function is called automatically during module initialization
 * @see Job
 * @see TransferJob
 * @see VirtualNode
 */
void job_bindings(const py::module_& m);

#endif