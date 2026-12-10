# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

# pyright: reportCallIssue=false
# pyright: reportAttributeAccessIssue=false
"""Torch FX pattern and pass definitions used by the TRACE frontend.

This module defines reusable FX rewrite patterns that replace PyTorch operator
subgraphs with TRACE custom ops, along with pass-style graph cleanup utilities
used before lowering into the layer/job graph representation.
"""

import re
import torch
from .utils import BasePattern, PassReplace
from .trace_ops import layer_norm_impl, rms_norm_impl
from ..torch_compile_backend.dshape_prop import dshape_prop, get_node_shape, arg_to_sym
from functools import partial
from typing import List  # noqa: F401


class MMPattern(BasePattern):
    """Replace matrix multiplication with a TRACE dense-layer op.

    This pattern matches ``aten.mm(x, aten.t(y))`` and rewrites it to
    ``trace_ops.dense_layer(x, y, None)``. The replacement preserves the
    original untransposed weight tensor as the dense-layer operand, leaving the
    transpose implicit in the custom op implementation.

    See Also:
        - :func:`tracesim.ops.trace_ops.dense_layer_impl`
        - :class:`AddMMPatternSplit`
        - :class:`AddMMPatternMerged`
    """

    @staticmethod
    def pattern_to_match(x, y):
        p = torch.ops.aten.t.default(y)
        return torch.ops.aten.mm.default(x, p)

    @staticmethod
    def replacement(x, y):
        return torch.ops.trace_ops.dense_layer.default(x, y, None)


class AddMMPatternSplit(BasePattern):
    """Split fused ``addmm`` into a dense-layer op followed by tensor addition."""

    @staticmethod
    def pattern_to_match(x, y, z):
        p = torch.ops.aten.t.default(y)
        return torch.ops.aten.addmm.default(z, x, p)

    @staticmethod
    def replacement(x, y, z):
        mm_result = torch.ops.trace_ops.dense_layer.default(x, y, None)
        return torch.ops.aten.add.Tensor(z, mm_result)


class AddMMPatternMerged(BasePattern):
    """Replace fused ``addmm`` with a bias-aware TRACE dense-layer op."""

    @staticmethod
    def pattern_to_match(x, y, z):
        p = torch.ops.aten.t.default(y)
        return torch.ops.aten.addmm.default(z, x, p)

    @staticmethod
    def replacement(x, y, z):
        return torch.ops.trace_ops.dense_layer.default(x, y, z)


class FusedConvRelu(BasePattern):
    """Fuse convolution followed by ReLU into a single TRACE custom op.

    Note that fused_conv_relu doesn't exist currently.
    """

    @staticmethod
    def pattern_to_match(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    ):
        c = torch.ops.aten.convolution.default(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
        return torch.ops.aten.relu.default(c)

    @staticmethod
    def replacement(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    ):
        return torch.ops.trace_ops.fused_conv_relu.default(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )


class FusedAddRelu(BasePattern):
    """Fuse tensor addition followed by ReLU into a single TRACE custom op.

    Note that fused_add_relu doesn't exist currently.
    """

    @staticmethod
    def pattern_to_match(s, other):
        c = torch.ops.aten.add.Tensor(s, other)
        return torch.ops.aten.relu.default(c)

    @staticmethod
    def replacement(s, other):
        return torch.ops.trace_ops.fused_add_relu.default(s, other)


class Eq(BasePattern):
    """Replace Python equality on FX values with the ``trace_ops.eq_value`` op.

    Note that eq_value doesn't exist currently.
    """

    @staticmethod
    def pattern_to_match(x, y):
        x = x == y
        return x

    @staticmethod
    def replacement(x, y):
        return torch.ops.trace_ops.eq_value.default(x, y)


class ViewToReshape(BasePattern):
    """Normalize ``aten.view`` calls into ``aten.reshape`` calls."""

    @staticmethod
    def pattern_to_match(x, y):
        return torch.ops.aten.view.default(x, y)

    @staticmethod
    def replacement(x, y):
        return torch.ops.aten.reshape.default(x, y)


class UnsafeViewToReshape(BasePattern):
    """Normalize ``aten._unsafe_view`` calls into ``aten.reshape`` calls."""

    @staticmethod
    def pattern_to_match(x, y):
        return torch.ops.aten._unsafe_view.default(x, y)

    @staticmethod
    def replacement(x, y):
        return torch.ops.aten.reshape.default(x, y)


class Power(BasePattern):
    """Replace exponentiation syntax with the ``trace_ops.power`` custom op.

    Note that power doesn't exist currently.
    """

    @staticmethod
    def pattern_to_match(x, y):
        return x**y

    @staticmethod
    def replacement(x, y):
        return torch.ops.trace_ops.power.default(x, y)


class TwoReshapePattern(BasePattern):
    """Collapse consecutive reshape operations into a single reshape."""

    @staticmethod
    def pattern_to_match(a, b, c):
        a = torch.ops.aten.reshape.default(a, b)
        return torch.ops.aten.reshape.default(a, c)

    @staticmethod
    def replacement(a, b, c):
        return torch.ops.aten.reshape.default(a, c)


class LayerNorm(BasePattern):
    """Replace the expanded layer-norm computation with ``trace_ops.layer_norm``.

    Note that layer_norm doesn't exist currently.
    """

    pattern_to_match = staticmethod(layer_norm_impl)

    @staticmethod
    def replacement_impl(*args, **kwargs):
        """Build the replacement call for the layer-norm pattern match."""
        return torch.ops.trace_ops.layer_norm.default(*args, **kwargs)


class RMSNorm(BasePattern):
    """Replace the expanded RMS-norm computation with ``trace_ops.rms_norm``."""

    pattern_to_match = staticmethod(rms_norm_impl)

    @staticmethod
    def replacement_impl(*args, **kwargs):
        """Build the replacement call for the RMS-norm pattern match."""
        return torch.ops.trace_ops.rms_norm.default(*args, **kwargs)


class ArgNameChange(PassReplace):
    """Rename FX placeholder-style argument nodes to schema-derived names."""

    original_names = {}

    def transform(self, graph_module: torch.fx.GraphModule):
        """Rename matching argument nodes in place.

        Args:
            graph_module: FX graph module whose placeholder-like nodes are
                renamed based on the first consuming operator schema.
        """
        for node in graph_module.graph.nodes:
            if "arg" in node.name and "argmax" not in node.name:
                first_user = list(node.users)[0]
                arg_idx = first_user.args.index(node)
                arg_name = first_user.target._schema.arguments[arg_idx].name  # type: ignore
                arg_number = re.match(r"arg([0-9]+)", node.name)
                assert arg_number is not None
                self.original_names[node.name] = arg_name + "_" + arg_number[1]
                node.target = self.original_names[node.name]
                node.name = self.original_names[node.name]

    def ensures(self, graph_module: torch.fx.GraphModule):
        """Update stored input metadata to match renamed argument nodes.

        Args:
            graph_module: FX graph module associated with the renamed inputs.
        """
        original_inputs = self.inputs.copy()
        self.inputs.clear()
        self.input_names.clear()
        for input_name, input_value in original_inputs.items():
            self.inputs[self.original_names[input_name]] = input_value
            self.input_names.append(self.original_names[input_name])


class NodesToReshape(PassReplace):
    """Rewrite selected shape-changing ops into reshape calls."""

    convert_ops = [torch.ops.aten.unsqueeze.default]

    def requires(self, graph_module: torch.fx.GraphModule) -> None:
        """Populate node shape metadata before rewriting.

        Args:
            graph_module: FX graph module whose node metadata should be updated.
        """
        # Determine the shapes and dtypes of all nodes.
        dshape_prop(graph_module, inputs=self.inputs)

    def transform(self, graph_module: torch.fx.GraphModule):
        """Convert supported nodes to reshape calls with symbolic dimensions.

        Args:
            graph_module: FX graph module to rewrite in place.
        """
        sym_args = {}
        for node in graph_module.graph.nodes:
            if "arg" in node.name and node.meta["type"] == torch.SymInt:
                sym_args[str(node.meta["val"])] = node
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target in self.convert_ops:
                node.target = torch.ops.aten.reshape.default
                reshape_shape = list(get_node_shape(node))
                for idx, dim in enumerate(reshape_shape):
                    if isinstance(dim, torch.SymInt):
                        reshape_shape[idx] = sym_args[str(dim)]
                node.args = (node.args[0], reshape_shape)


class RemoveUselessOps(PassReplace):
    """Remove shape-preserving or otherwise redundant FX operations."""

    potentially_useless_ops = [
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.expand.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.select.int,
    ]

    def requires(self, graph_module: torch.fx.GraphModule) -> None:
        """Populate node shape metadata before elimination checks.

        Args:
            graph_module: FX graph module whose node metadata should be updated.
        """
        # Determine the shapes and dtypes of all nodes.
        dshape_prop(graph_module, inputs=self.inputs)

    def recursive_apply(self, graph_module: torch.fx.GraphModule):
        """Apply one elimination pass over removable operations.

        Args:
            graph_module: FX graph module to simplify.

        Returns:
            ``True`` if the graph was modified during the pass, otherwise
            ``False``.
        """
        graph_modified = False
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target in self.potentially_useless_ops:
                can_remove_node = True
                if get_node_shape(node.all_input_nodes[0]) == get_node_shape(node):
                    pass
                else:
                    removable_users = []
                    for user in node.users:
                        if user.target in self.potentially_useless_ops and get_node_shape(
                            node.all_input_nodes[0]
                        ) == get_node_shape(user):
                            removable_users.append(user)
                        else:
                            can_remove_node = False
                    if not can_remove_node:
                        continue
                    for user in removable_users:
                        user_users = list(list(node.users.keys())[0].users)
                        for user_user in user_users:
                            user_user.replace_input_with(user, node)
                        graph_module.graph.erase_node(user)
                if can_remove_node:
                    graph_modified = True
                    for user in list(node.users):
                        user.replace_input_with(node, node.args[0])
                    graph_module.graph.erase_node(node)
        return graph_modified

    def transform(self, graph_module: torch.fx.GraphModule):
        """Repeatedly remove redundant operations until the graph stabilizes.

        Args:
            graph_module: FX graph module to simplify.

        Raises:
            RuntimeError: If simplification still changes the graph after
                10 iterations.
        """
        iteration = 0
        while self.recursive_apply(graph_module):
            self.requires(graph_module)
            iteration += 1
            if iteration == 10:
                raise RuntimeError("Iterated 10 times in RemoveUselessOps")


class ReshapeElementWiseReshape(PassReplace):
    """Remove reshape pairs around selected elementwise operations."""

    elementwise_ops = [torch.ops.aten.gelu.default]

    def requires(self, graph_module: torch.fx.GraphModule) -> None:
        """Populate node shape metadata before rewrite checks.

        Args:
            graph_module: FX graph module whose node metadata should be updated.
        """
        # Determine the shapes and dtypes of all nodes.
        dshape_prop(graph_module, inputs=self.inputs)

    def transform(self, graph_module: torch.fx.GraphModule):
        """Remove reshape wrappers when an elementwise op preserves shape.

        Args:
            graph_module: FX graph module to rewrite in place.
        """
        for node in graph_module.graph.nodes:
            if (
                node.op == "call_function"
                and node.target in self.elementwise_ops
                and node.all_input_nodes[0].target == torch.ops.aten.reshape.default
            ):
                prev_node = node.all_input_nodes[0]
                can_remove_prev_node = len(prev_node.users) == 1
                removable_users = []
                for user in node.users:
                    if (
                        list(get_node_shape(prev_node.all_input_nodes[0]))
                        == arg_to_sym(user.args[1])[0]
                    ):
                        removable_users.append(user)
                    else:
                        can_remove_prev_node = False
                for user in removable_users:
                    user_users = list(list(node.users.keys())[0].users)
                    for user_user in user_users:
                        user_user.replace_input_with(user, node)
                    graph_module.graph.erase_node(user)
                if can_remove_prev_node:
                    node.replace_input_with(node.prev, node.prev.prev)
                    graph_module.graph.erase_node(node.prev)


cleaning_patterns = [
    ViewToReshape,  # Use this instead of NodesToReshape b/c nicer node naming
    UnsafeViewToReshape,
    # NodesToReshape,
    partial(TwoReshapePattern, recursive=True),
    RemoveUselessOps,
]
"""Default FX cleanup passes applied before higher-level pattern rewrites.

This list contains normalization and simplification passes used to reduce
redundant shape-manipulation nodes before more semantic rewrites are applied.

Contents:
    - :class:`ViewToReshape`
    - :class:`UnsafeViewToReshape`
    - ``partial(TwoReshapePattern, recursive=True)``
    - :class:`RemoveUselessOps`
"""

common_patterns = [
    AddMMPatternSplit,
    MMPattern,
    ReshapeElementWiseReshape,
    # ArgNameChange,
]
"""Common FX rewrite patterns used in TRACE frontend preprocessing.

These patterns replace frequently occurring PyTorch subgraphs with TRACE-aware
operations or simplify graph structure before lowering.

Contents:
    - :class:`AddMMPatternSplit`
    - :class:`MMPattern`
    - :class:`ReshapeElementWiseReshape`
"""
