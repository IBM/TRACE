# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Identification of the dimensions that Dynamo treats as dynamic.

Dynamo's captured graph is the only place where it is known which input dimensions are
dynamic (``mark_dynamic``, ``specialize_on`` and automatic dynamic shapes). AOT Autograd
re-creates the symbols of its own graph and, depending on the PyTorch version, makes
dimensions symbolic that Dynamo considers static (e.g. weight shapes). Those extra
symbols can never be resolved at execution time, so the lowering must concretize them.

The dynamic dimensions are therefore recorded from the Dynamo graph and mapped
positionally onto the AOT graph inputs.
"""

import torch


def get_dynamic_dims(dynamo_gm) -> list[tuple[int, ...]]:
    """Return, for every tensor placeholder of a Dynamo graph, the indices of its symbolic dims.

    Args:
        dynamo_gm: FX GraphModule captured by Dynamo (before AOT Autograd).

    Returns:
        One tuple per tensor placeholder, in placeholder order. ``SymInt`` placeholders are
        skipped because AOT Autograd drops the ones it does not need.
    """
    return [
        tuple(
            i
            for i, dim in enumerate(node.meta["example_value"].shape)
            if isinstance(dim, torch.SymInt)
        )
        for node in dynamo_gm.graph.nodes
        if node.op == "placeholder" and isinstance(node.meta["example_value"], torch.Tensor)
    ]


def get_dynamic_symbols(fake_tensor_inputs, dynamic_dims) -> set[str]:
    """Map Dynamo's dynamic dimensions onto the symbols of the AOT graph inputs.

    Args:
        fake_tensor_inputs: Inputs of the AOT graph (fake tensors or ``SymInt``).
        dynamic_dims: Result of :func:`get_dynamic_dims` for the matching Dynamo graph.

    Returns:
        Names of the symbols that must stay symbolic in the lowered graph.
    """
    tensor_inputs = [inp for inp in fake_tensor_inputs if isinstance(inp, torch.Tensor)]
    assert len(tensor_inputs) == len(dynamic_dims), (
        f"AOT graph has {len(tensor_inputs)} tensor inputs but the Dynamo graph "
        f"has {len(dynamic_dims)} tensor placeholders"
    )
    return {
        str(tensor.shape[dim])
        for tensor, dims in zip(tensor_inputs, dynamic_dims, strict=True)
        for dim in dims
        if isinstance(tensor.shape[dim], torch.SymInt)
    }
