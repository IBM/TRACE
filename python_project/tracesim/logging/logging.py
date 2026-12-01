# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Logger configuration and convenience interface for TRACE.

This module provides a convenient logging interface for TRACE, automatically
configuring Python's logging system with Rich console formatting for enhanced
readability. It also adds a custom TRACE logging level to match spdlog's trace
level used in the C++ components.

The module exposes standard logging functions and constants directly, allowing
users to import from tracesim.logging and capture the TRACE logging level, without
having to also import the standard logging module.

Example:
    Using TRACE logging interface::

        from tracesim.logging import logging

        logging.info("Starting TRACE compilation")
        logging.debug("Processing layer 5")
        logging.log(logging.TRACE, "Detailed trace information")

    Using standard logging with TRACE configuration::

        import logging
        from tracesim.logging import logging as trace_logging  # Initializes config

        logging.info("This uses TRACE's Rich formatting")

Note:
    This module automatically configures logging when imported, setting up:
    - Rich console handler for colored, formatted output
    - DEBUG level as default
    - Custom TRACE level (5) for finest-grained logging
    - Simplified message format without module names

    The TRACE level matches spdlog's trace level used in TRACE's C++ components,
    enabling consistent logging granularity across the Python/C++ boundary.

See Also:
    - :class:`CompileOptions`: Uses log_level property for runtime level control
    - :mod:`rich.logging`: Rich console formatting library
"""

import logging
from rich.logging import RichHandler
from typing import Final

#: Custom TRACE logging level
#: Matches spdlog's trace level for consistency with C++ components.
TRACE: Final[int] = 5

#: Standard logging levels
DEBUG: Final[int] = logging.DEBUG
INFO: Final[int] = logging.INFO
WARNING: Final[int] = logging.WARNING
ERROR: Final[int] = logging.ERROR
CRITICAL: Final[int] = logging.CRITICAL
NOTSET: Final[int] = logging.NOTSET

# Expose standard logging functions for convenience
log = logging.log
debug = logging.debug
info = logging.info
warning = logging.warning
error = logging.error
exception = logging.exception
critical = logging.critical
fatal = logging.fatal
disable = logging.disable

# The spdlog library has a trace level too. Add a corresponding
# level to the python module.
logging.addLevelName(TRACE, "TRACE")

# Configure logging automatically on module import
logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler()],
)


def trace(msg, *args, **kwargs):
    """
    Log a message with severity 'TRACE'
    """
    logging.log(TRACE, msg, *args, **kwargs)
