/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file aten.h
 * @brief PyTorch ATen operation wrapper for dynamic operation execution.
 *
 * This file provides a thin wrapper around PyTorch's ATen operation registry,
 * enabling TRACE to execute PyTorch operations dynamically during graph execution
 * without reimplementing operation kernels. The wrapper handles:
 * - Operation name normalization (mapping overloaded names to canonical forms)
 * - Dynamic operation dispatch via PyTorch's JIT operator registry
 * - Special case handling (e.g., view → reshape conversion)
 *
 * The ATen wrapper is used by VirtualNode::forward() to execute operations
 * during LayerJobGraph execution.
 *
 * @see VirtualNode::forward()
 * @see LayerJobGraph::execute()
 */

#ifndef ATEN_H
#define ATEN_H

#include <string>
#include "../utils/forward_decl/pybind11.h"

namespace py = pybind11;

/**
 * @brief Executes a PyTorch ATen operation by name with dynamic dispatch.
 *
 * This function provides dynamic execution of PyTorch operations by:
 * 1. Normalizing the operation name (handling overloads)
 * 2. Special case handling (e.g., converting view to reshape)
 * 3. Looking up the operation in PyTorch's JIT operator registry
 * 4. Dispatching to the appropriate overload based on argument types
 *
 * The function supports both aten:: and trace_ops:: namespaced operations.
 * Operations outside these namespaces return an empty Python object.
 *
 * @param op_name Fully qualified operation name (e.g., "aten::add.Tensor", "aten::mm")
 * @param args Positional arguments for the operation
 * @param kwargs Keyword arguments for the operation
 * @return Result of the operation as a Python object (typically a torch.Tensor)
 *
 * @par Special Cases
 * - "aten::view" is automatically converted to "aten::reshape" to handle non-contiguous tensors
 * - Overloaded operation names (e.g., "aten::add.Tensor") are normalized to base names
 *
 * @par Example
 * @code
 * // Execute matrix multiplication
 * py::object result = execute_aten_op("aten::mm", args, kwargs);
 *
 * // Execute addition with overload
 * py::object sum = execute_aten_op("aten::add.Tensor", args, kwargs);
 * @endcode
 *
 * @note Returns empty Python object for operations outside aten:: and trace_ops:: namespaces
 * @see normalize_aten_op_name()
 */
py::object execute_aten_op(const std::string& op_name, const py::args& args, const py::kwargs& kwargs);

/**
 * @brief Normalizes overloaded ATen operation names to canonical forms.
 *
 * Maps PyTorch's overloaded operation names (with type suffixes) to their
 * canonical base names. This normalization is necessary because PyTorch's
 * operator registry uses base names for lookup.
 *
 * The function uses a static mapping table to perform the normalization.
 * If the operation name is not in the mapping, it is returned unchanged.
 *
 * @param name Operation name to normalize (e.g., "aten::add.Tensor")
 * @return Normalized operation name (e.g., "aten::add")
 *
 * @par Supported Mappings
 * - "aten::slice.Tensor" → "aten::slice"
 * - "aten::transpose.int" → "aten::transpose"
 * - "aten::add.Tensor" → "aten::add"
 * - "aten::sub.Tensor" → "aten::sub"
 * - "aten::divide.Scalar" → "aten::div"
 * - "aten::flatten.using_ints" → "aten::flatten"
 *
 * @par Example
 * @code
 * std::string normalized = normalize_aten_op_name("aten::add.Tensor");
 * // normalized == "aten::add"
 *
 * std::string unchanged = normalize_aten_op_name("aten::mm");
 * // unchanged == "aten::mm" (no mapping exists)
 * @endcode
 *
 * @note Returns reference to avoid unnecessary string copies
 * @see execute_aten_op()
 */
const std::string& normalize_aten_op_name(const std::string& name);

#endif