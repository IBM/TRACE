# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Modular implementation of the TRACE performance explorer.

The package exposes :func:`main`, the command-line entry point, and keeps the
implementation in focused submodules.
"""

from .cli import main

__all__ = ["main"]
