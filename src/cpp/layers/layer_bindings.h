/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file layer_bindings.h
 * @brief Python bindings for layer node types and symbolic dimensions.
 *
 * This file declares the binding function that exposes C++ layer classes to Python
 * via pybind11. These bindings enable Python code to construct and manipulate
 * VirtualNode, GlobalIOLayer, argument, and SymDim objects, which form the core
 * node types in TRACE layer job graphs before hardware lowering.
 *
 * The bindings provide full access to:
 * - SymDim: Symbolic dimension handling for dynamic tensor shapes
 * - argument: Operation argument representation with types and shapes
 * - VirtualNode: Abstract operation nodes with tensor metadata
 * - GlobalIOLayer: Input/output boundary nodes
 *
 * @see layer_bindings.cpp
 * @see VirtualNode
 * @see GlobalIOLayer
 * @see SymDim
 * @see argument
 */

#ifndef LAYER_BINDINGS_H
#define LAYER_BINDINGS_H
#include "../utils/forward_decl/pybind11.h"

/**
 * @brief Registers layer node types and symbolic dimensions with the Python module.
 *
 * Exposes the following classes to Python:
 *
 * **SymDim**: Symbolic dimension class
 * - Constructors: SymDim(int), SymDim(str, hint=int)
 * - Methods: isConcrete(), concreteInt(), symInt()
 * - Special methods: __deepcopy__, __str__, __repr__
 *
 * **argument**: Operation argument class
 * - Constructor: argument(type, optional, constant_value=None)
 * - Methods: type(), optional(), constantValue() (getter/setter), shape() (getter/setter)
 * - Special methods: __str__, __repr__
 *
 * **VirtualNode**: Abstract operation node class
 * - Constructor with full parameter set (id, op_name, mapping, input_arguments, tensor_sizes, dynamic_dims, start_time, end_time)
 * - Methods: clone(), opName() (getter/setter), mapping() (getter/setter), tensorSizes() (multiple overloads),
 *   inputArguments(), unlocked() (getter/setter), forward(), dict(), startTime() (getter/setter),
 *   endTime() (getter/setter), time() (getter/setter)
 *
 * **GlobalIOLayer**: Input/output boundary node class (inherits from VirtualNode)
 * - Constructor with parameters (id, name, tensor_sizes, dynamic_dims, is_input, list, start_time, end_time)
 * - Methods: clone(), isInput(), plus inherited VirtualNode methods
 *
 * @param m Python module to register bindings with
 *
 * @par Python Usage Example
 * @code{.python}
 * import tracesim.trace_bindings as traceb
 *
 * # Create symbolic dimension
 * batch_size = traceb.SymDim("batch_size", hint=32)
 * seq_len = traceb.SymDim(128)  # Concrete
 *
 * # Create argument
 * arg = traceb.argument("Tensor", optional=False)
 * arg.shape([batch_size, seq_len])
 *
 * # Create virtual node
 * node = traceb.VirtualNode(
 *     id=0,
 *     op_name="aten::mm",
 *     mapping="tile_vmm",
 *     input_arguments={"x": arg},
 *     tensor_sizes=[[batch_size, seq_len]],
 *     dynamic_dims=[]
 * )
 *
 * # Create I/O layer
 * input_layer = traceb.GlobalIOLayer(
 *     id=1,
 *     name="input",
 *     tensor_sizes=[[batch_size, seq_len]],
 *     dynamic_dims=[],
 *     is_input=True
 * )
 * @endcode
 *
 * @see SymDim
 * @see argument
 * @see VirtualNode
 * @see GlobalIOLayer
 */
void layer_bindings(const py::module_& m);

#endif