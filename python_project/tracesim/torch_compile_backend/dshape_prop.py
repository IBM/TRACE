# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Dynamic shape propagation for PyTorch FX graphs.

This module provides utilities for propagating tensor shapes through PyTorch FX
graphs, handling both concrete and symbolic dimensions. It extracts shape
information from FX node metadata and converts dimensions to TRACE's SymDim
representation for dynamic shape support.

The main components are:
    - dshape_prop: Propagate shapes through an FX graph
    - get_node_shape: Extract shape from FX node metadata
    - arg_to_sym: Convert arguments to symbolic dimension representation
    - is_input: Check if a node is an input placeholder

See Also:
    - :class:`tracesim.trace_bindings.SymDim`: Symbolic dimension representation
    - :func:`torch.fx.passes.shape_prop.ShapeProp`: PyTorch shape propagation
"""

import torch
from torch.fx.passes.shape_prop import ShapeProp
from types import NoneType
import tracesim.trace_bindings as traceb


def is_input(node: torch.fx.Node) -> bool:
    """Check if an FX node represents an input or attribute.

    Args:
        node: FX Node to check.

    Returns:
        True if the node is a placeholder or get_attr operation, False otherwise.
    """
    return node.op in ["placeholder", "get_attr"]


def get_node_shape(node: torch.fx.Node):
    """Extract tensor shape from FX node metadata.

    Retrieves the output shape of an FX node from its metadata, handling
    various metadata formats and special cases like symbolic integers and
    multi-output operations.

    Args:
        node: FX Node to extract shape from.

    Returns:
        Tensor shape as torch.Size, list of shapes for multi-output nodes,
        or [1] for scalar symbolic values. Returns [-1] if shape cannot
        be determined.

    Raises:
        NotImplementedError: If the metadata format is not recognized.

    Note:
        The function checks multiple metadata keys in order:
        1. tensor_meta.shape - Standard tensor metadata
        2. val.shape - Alternative metadata format
        3. val as SymInt/SymBool - Symbolic scalar values
        4. type as SymInt/NoneType - Type-based inference

    Example:
        Extracting shapes from all nodes::

            for node in gm.graph.nodes:
                shape = get_node_shape(node)
                print(f"{node.name}: {shape}")
    """
    if "tensor_meta" in node.meta:
        if hasattr(node.meta["tensor_meta"], "shape"):
            return node.meta["tensor_meta"].shape
        elif isinstance(node.meta["tensor_meta"], (tuple, list)) and all(
            hasattr(v, "shape") for v in node.meta["tensor_meta"]
        ):
            return [v.shape for v in node.meta["tensor_meta"]]
        else:
            raise NotImplementedError
    elif "val" in node.meta:
        if hasattr(node.meta["val"], "shape"):
            return node.meta["val"].shape
        elif isinstance(node.meta["val"], (tuple, list)) and all(
            hasattr(v, "shape") for v in node.meta["val"]
        ):
            return [v.shape for v in node.meta["val"]]
        elif isinstance(node.meta["val"], torch.SymInt):
            return [1]  # Single value.
        elif isinstance(node.meta["val"], torch.SymBool):
            return [1]  # Single value.
        else:
            raise NotImplementedError
    elif "type" in node.meta and node.meta["type"] == torch.SymInt or node.meta["type"] == NoneType:
        return [1]  # Single value.
    else:
        return [-1]
        # raise NotImplementedError


def arg_to_sym(arg: list, concretize: bool = False) -> list:
    """Convert argument list to symbolic dimension representation.

    Transforms a list of arguments (which may contain FX nodes, integers, or
    symbolic values) into TRACE SymDim objects for handling dynamic shapes.

    Args:
        arg: List of argument values to convert. May contain FX nodes,
            integers, or symbolic dimensions.
        concretize: If True, resolve symbolic dimensions to their hint values.
            If False, preserve symbolic expressions. Defaults to False.

    Returns:
        List where FX nodes are converted to SymDim objects and concrete
        values are preserved or wrapped in SymDim as appropriate.

    Note:
        The conversion behavior depends on whether the argument list contains
        any FX nodes:
        - If no nodes present: concrete values are preserved as-is
        - If nodes present: concrete values are wrapped in SymDim for consistency
        This behavoir feels fragile, but works for now. Will need to be made more
        robust when exceptions occur.

    Example:
        Converting mixed arguments::

            args = [2, node1, 4]  # node1 is an FX node
            sym_args = arg_to_sym(args, concretize=False)
            # Result: [SymDim(2), SymDim("s0", hint=128), SymDim(4)]

        Concretizing symbolic dimensions::

            sym_args = arg_to_sym(args, concretize=True)
            # Result: [SymDim(2), 128, SymDim(4)]

    See Also:
        - :class:`tracesim.trace_bindings.SymDim`: Symbolic dimension class
    """
    symbolized_args = []
    contains_node = any(isinstance(a, torch.fx.node.Node) for a in arg)
    for item in arg:
        if not isinstance(item, torch.fx.node.Node):
            if not contains_node:
                symbolized_args.append(item)
            else:
                symbolized_args.append(traceb.SymDim(item))
        else:
            if concretize:
                symbolized_args.append(item.meta["val"].node.hint)
            else:
                symbolized_args.append(
                    traceb.SymDim(item.meta["val"].__str__(), item.meta["val"].node.hint)
                )
    return symbolized_args


def dshape_prop(gm: torch.fx.GraphModule, inputs: list) -> dict:
    """Propagate shapes through an FX graph and extract node shapes.

    Runs PyTorch's shape propagation pass on the graph and collects the
    resulting shape information for all nodes.

    Args:
        gm: PyTorch FX GraphModule to propagate shapes through.
        inputs: List of input tensors (fake or real) for shape inference.

    Returns:
        Dictionary mapping node names to their output shapes. Shapes may be
        torch.Size objects, lists of shapes (for multi-output nodes), or
        special values like [1] for scalars.

    Example:
        Basic shape propagation::

            from tracesim.torch_compile_backend.dshape_prop import dshape_prop

            node_shapes = dshape_prop(gm, fake_tensor_inputs)
            print(f"Output shape: {node_shapes['output']}")

    Note:
        This function modifies the graph's node metadata in-place by adding
        shape information. The original graph is not structurally changed.

    See Also:
        - :func:`get_node_shape`: Extracts shape from individual nodes
        - :class:`torch.fx.passes.shape_prop.ShapeProp`: PyTorch shape propagation
    """
    ShapeProp(gm).propagate(*inputs)
    node_shapes = {}
    for node in gm.graph.nodes:
        node_shapes[node.name] = get_node_shape(node)

    return node_shapes
