# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compatibility wrapper for the modular performance explorer package.

This script preserves the original `python performance_explorer.py ...` command
while the implementation lives in :mod:`perfexp`.
"""

from perfexp.cli import main


if __name__ == "__main__":
    main()
