# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Operation mapping utilities for PyTorch FX to TRACE conversion.

This module provides utilities for mapping PyTorch operations to TRACE operations
during FX graph conversion. It includes mappings for builtin operations, symbolic
operations, and utilities for extracting operation metadata from FX nodes.

The main components are:
    - builtin_map: Maps builtin operation names to PyTorch ops
    - sym_targets: Set of symbolic operations requiring special handling
    - det_generic_kwargs: Extracts operation metadata from FX nodes
    - trace_ops_map: Registry for custom TRACE operation mappings

See Also:
    - :func:`torch_fx_to_layer_job_graph.construct_layer_job_graph`: Uses these mappings
    - :mod:`tracesim.ops.trace_ops`: TRACE operation definitions
"""

import tracesim.trace_bindings as traceb
import torch
from collections.abc import Iterable
import tracesim.logging.logging as logging

#: Mapping from builtin operation names to PyTorch operation overloads.
#:
#: This dictionary maps string operation names (used in FX node names) to their
#: corresponding PyTorch operation implementations. Used to resolve builtin
#: operations like addition and multiplication during graph conversion.
#:
builtin_map = {
    "getitem": torch.ops.trace_ops.getitem.default,
    "add": torch.ops.aten.add.default,
    "sub": torch.ops.aten.sub.default,
    "mul": torch.ops.aten.mul.default,
}

#: Set of symbolic operations requiring special handling during conversion.
#:
#: These operations don't follow the standard PyTorch operation schema and
#: require custom argument extraction logic. They typically operate on
#: symbolic dimensions rather than tensors.
#:
#: Note:
#:     This list needs to be expanded as more symbolic operations are encountered.
sym_targets = {
    torch.sym_sum,
    torch.sym_min,
    torch.sym_max,
    torch.sym_not,
}


def det_generic_kwargs(node: torch.fx.Node, current_node_id: int) -> dict:
    """Extract operation metadata from an FX node for generic operations.

    Determines the operation name, input arguments, and output tensor sizes
    from an FX node, handling both schema-defined arguments and concrete
    constant values. This function is used for OpOverloadPacket nodes that
    don't have a specific overload selected.

    Args:
        node: FX Node to extract metadata from.
        current_node_id: Unique identifier to assign to this operation.

    Returns:
        Dictionary containing operation metadata with keys:
            - "id": Node identifier (int)
            - "op_name": Qualified operation name (str)
            - "input_arguments": Dictionary of argument objects
            - "tensor_sizes": Output tensor shape(s)

    Note:
        The function updates argument types when concrete values are provided,
        logging warnings when the actual type differs from the schema type.
        This is necessary because FX nodes may have constant arguments that
        differ from the schema's expected types.

    Note:
        This function may be unused.

    Example:
        Extracting metadata from an FX node::

            kwargs = det_generic_kwargs(node, current_node_id=5)
            # Result: {
            #     "id": 5,
            #     "op_name": "aten::add",
            #     "input_arguments": {...},
            #     "tensor_sizes": [torch.Size([2, 3])]
            # }

    See Also:
        - :func:`torch_fx_to_layer_job_graph.construct_layer_job_graph`: Uses this function
        - :class:`tracesim.trace_bindings.argument`: Argument object type
    """
    raise NotImplementedError("When is this used?")
    arguments = {
        arg.name: traceb.argument(
            type=str(arg.type),
            optional=(arg.default_value is not None),
        )
        for arg in node.target.default._schema.arguments
    }

    for arg_name, arg in zip(arguments, node.args, strict=False):
        if not isinstance(arg, torch.fx.node.Node) and not (
            isinstance(arg, Iterable) and all(isinstance(item, torch.fx.node.Node) for item in arg)
        ):
            if arguments[arg_name].type() != type(arg).__name__:
                logging.warning(
                    f"Updating arg {arg_name} from type {arguments[arg_name].type()} to {type(arg).__name__}"
                )
            arguments[arg_name] = traceb.argument(
                type=type(arg).__name__,
                optional=arguments[arg_name].optional(),
                constant_value=arg,
            )

    return {
        "id": current_node_id,
        "op_name": node.target._qualified_op_name,
        "input_arguments": arguments,
        "tensor_sizes": [node.shape] if node.shape is torch.Size else node.shape,
    }


# Not sure this is ever used
trace_ops_map = {}
