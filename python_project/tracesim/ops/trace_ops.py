# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Implementations of TRACE custom operators backed by PyTorch ops.

This module defines Python implementations for operators registered under the
``trace_ops::`` namespace. These functions provide the executable behavior used
during FX rewriting, fake execution, and runtime evaluation of TRACE-specific
operations.
"""

from .utils import register_trace_op
import torch
from torch import Tensor
from typing import Optional, List
from copy import deepcopy


@register_trace_op("dense_layer")
def dense_layer_impl(self: Tensor, mat2: Tensor, bias: Optional[Tensor]) -> Tensor:
    """Implement the ``trace_ops::dense_layer`` custom op.

    This function treats ``mat2`` as an untransposed weight tensor and applies
    an internal transpose before dispatching to PyTorch matrix multiplication.
    When ``bias`` is provided, it uses ``aten.addmm``; otherwise it uses
    ``aten.matmul``.

    Args:
        self: Input activation tensor.
        mat2: Weight tensor stored in untransposed form.
        bias: Optional bias tensor added through ``aten.addmm`` when present.

    Returns:
        The dense-layer result tensor.
    """
    mat2 = torch.ops.aten.t.default(mat2)
    if bias is None:
        return torch.ops.aten.matmul.default(self, mat2)
    else:
        return torch.ops.aten.addmm.default(bias, self, mat2)


@register_trace_op("passthrough_list")
def passthrough_list_impl(self: List[Tensor]) -> List[Tensor]:
    """Return a deep-copied list of tensors.

    Args:
        self: Input tensor list to forward.

    Returns:
        A deep copy of the input list.
    """
    return deepcopy(self)


@register_trace_op("getitem")
def getitem_impl(self: List[Tensor], idx: int) -> Tensor:
    """Return a cloned tensor selected from a tensor list.

    Args:
        self: Input tensor list.
        idx: Index of the tensor to extract.

    Returns:
        A clone of the tensor at ``idx``.
    """
    return self[idx].clone()


@register_trace_op("affine")
def affine_impl(self: Tensor, scale: Optional[Tensor], offset: Optional[Tensor]) -> Tensor:
    """Apply optional scale and offset tensors to an input tensor.

    The implementation multiplies by ``scale`` first when provided, then adds
    ``offset`` when provided.

    Args:
        self: Input tensor to transform.
        scale: Optional multiplicative factor tensor.
        offset: Optional additive offset tensor.

    Returns:
        The transformed tensor.
    """
    if scale is not None:
        self = self * scale
    if offset is not None:
        self = self + offset
    return self


@register_trace_op("layer_norm")
def layer_norm_impl(
    self: Tensor, ln_0: List[int], ln_1: Tensor, ln_2: Tensor, ln_3: float, idx: int
) -> Tensor:
    """Implement the ``trace_ops::layer_norm`` custom op.

    This function delegates to ``aten.native_layer_norm`` and returns one
    element from its tuple result according to ``idx``.

    Args:
        self: Input tensor to normalize.
        ln_0: Normalized shape argument passed to native layer norm.
        ln_1: Weight tensor.
        ln_2: Bias tensor.
        ln_3: Epsilon value.
        idx: Tuple index to return from the native layer-norm result.

    Returns:
        The selected tensor result from ``aten.native_layer_norm``.
    """
    ret = torch.ops.aten.native_layer_norm(self, ln_0, ln_1, ln_2, ln_3)
    return ret[idx]


@register_trace_op("rms_norm")
def rms_norm_impl(
    x: Tensor,
    dtype_0: torch.dtype,
    exponent: int,
    mean_dim: List[int],
    keep_dim: bool,
    norm: float,
    dtype_1: torch.dtype,
    m: Tensor,
) -> Tensor:
    """Implement the ``trace_ops::rms_norm`` custom op.

    This function wraps RMS normalization primitives in a single op.

    Args:
        x: Input tensor to normalize.
        dtype_0: Intermediate dtype used before exponentiation.
        exponent: Exponent applied to ``x`` before reduction.
        mean_dim: Dimensions reduced when computing the mean.
        keep_dim: Whether reduced dimensions are retained.
        norm: Scalar value added before reciprocal square root.
        dtype_1: Output dtype used before the final multiplication.
        m: Multiplicative weight tensor applied at the end.

    Returns:
        The RMS-normalized tensor.
    """
    x = torch.ops.aten._to_copy.default(x, dtype=dtype_0)
    pow = torch.ops.aten.pow.Tensor_Scalar(x, exponent)
    mean = torch.ops.aten.mean.dim(pow, mean_dim, keep_dim)
    normalized_mean = torch.ops.aten.add.Tensor(mean, norm)
    sqrt = torch.ops.aten.rsqrt.default(normalized_mean)
    mul = torch.ops.aten.mul.Tensor(x, sqrt)
    to_copy = torch.ops.aten._to_copy.default(mul, dtype=dtype_1)
    r = torch.ops.aten.mul.Tensor(m, to_copy)
    return r


@register_trace_op("floor_div")
def floor_div_impl(a: int, b: int) -> int:
    """Return the floor-division result for two integers.

    Args:
        a: Dividend.
        b: Divisor.

    Returns:
        The result of ``a // b``.
    """
    return a // b
