# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tracesim import trace_bindings


@pytest.mark.fast
def test_aten_op_kernel_executor():
    out = trace_bindings.execute_aten_op("aten::t", torch.rand(3, 4))
    assert out.shape == (4, 3)


@pytest.mark.fast
def test_custom_aten_op():
    input_tensor = torch.randn((10, 15))
    weight_tensor = torch.randn((30, 15))
    bias_tensor = torch.zeros((30))
    output_tensor = torch.ops.trace_ops.dense_layer(
        self=input_tensor, mat2=weight_tensor, bias=bias_tensor
    )
    assert output_tensor.shape == torch.Size([10, 30])
