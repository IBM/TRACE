# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

from .version import __version__ as __version__
from tracesim.ops import trace_ops as trace_ops


from tracesim.torch_compile_backend import register_trace_backend

register_trace_backend()
