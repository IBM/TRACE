# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Command-line wrapper for the modular performance explorer package.

Running `python performance_explorer.py ...` calls :func:`perfexp.cli.main`;
the implementation lives in :mod:`perfexp`.
"""

from perfexp.cli import main


if __name__ == "__main__":
    main()
