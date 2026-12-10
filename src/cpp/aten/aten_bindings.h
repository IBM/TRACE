/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file aten_bindings.h
 * @brief Python bindings for ATen operation wrapper functions.
 *
 * This file declares the pybind11 binding function that exposes the ATen
 * wrapper functions to Python. The bindings enable Python code to execute
 * PyTorch operations dynamically through the C++ wrapper layer.
 *
 * The bindings are registered in the main TRACE Python module during
 * initialization, making the ATen wrapper functions accessible from Python
 * as `tracesim.trace_bindings.execute_aten_op()` and
 * `tracesim.trace_bindings.normalize_aten_op_name()`.
 *
 * @see aten.h
 * @see execute_aten_op()
 * @see normalize_aten_op_name()
 */

#ifndef ATEN_BINDINGS_H
#define ATEN_BINDINGS_H

#include "../utils/forward_decl/pybind11.h"

/**
 * @brief Registers ATen wrapper functions as Python bindings.
 *
 * This function creates pybind11 bindings for the ATen wrapper functions,
 * exposing them to Python code. It is called during TRACE module initialization
 * to register the following functions:
 * - execute_aten_op: Dynamic PyTorch operation execution
 * - normalize_aten_op_name: Operation name normalization
 *
 * @param m The pybind11 module to register bindings in (typically trace_bindings)
 *
 * @par Registered Functions
 * After calling this function, the following are available in Python:
 * - `tracesim.trace_bindings.execute_aten_op(op_name, *args, **kwargs)`
 * - `tracesim.trace_bindings.normalize_aten_op_name(name)`
 *
 * @par Example Usage (from Python)
 * @code{.py}
 * import tracesim.trace_bindings as traceb
 *
 * # Execute an operation
 * result = traceb.execute_aten_op("aten::add", tensor1, tensor2)
 *
 * # Normalize an operation name
 * normalized = traceb.normalize_aten_op_name("aten::add.Tensor")
 * @endcode
 *
 * @note This function is called automatically during module initialization
 * @see execute_aten_op()
 * @see normalize_aten_op_name()
 */
void aten_bindings(py::module_& m);

#endif