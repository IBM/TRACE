# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Modular implementation of the TRACE performance explorer.

The package exposes :func:`main` for compatibility with the original monolithic
script while keeping implementation details in focused submodules.
"""

from .cli import main

__all__ = ["main"]
