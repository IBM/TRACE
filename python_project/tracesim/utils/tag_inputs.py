# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn


class TagInputs(nn.Module):
    def __init__(self, mod, arg_positions=None, kw_names=None):
        super().__init__()
        self.mod = mod
        self.arg_positions = arg_positions
        self.kw_names = kw_names
        self.t = torch.ops.aten.alias.default
        self.t._opname = "tagged_input"

    def forward(self, *args, **kwargs):
        tagged_args = tuple(
            (
                self.t(arg)
                if self.arg_positions is not None
                and i in self.arg_positions
                and isinstance(arg, torch.Tensor)
                else arg
            )
            for i, arg in enumerate(args)
        )

        tagged_kwargs = {
            k: (
                self.t(v)
                if self.kw_names is not None and k in self.kw_names and isinstance(v, torch.Tensor)
                else v
            )
            for k, v in kwargs.items()
        }

        return self.mod(*tagged_args, **tagged_kwargs)
