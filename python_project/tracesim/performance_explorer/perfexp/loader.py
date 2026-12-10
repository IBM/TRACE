# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Performance YAML loading and active-element traversal.

This module reads performance logger YAML files and extracts the active-cycle
segments used by the element activity timeline.
"""

from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

import yaml

from .models import ElementBars, Segment


def load_run_vals(yaml_filename: str) -> Any:
    """Load performance data from a YAML file.

    Args:
        yaml_filename: Path to the performance data YAML file.

    Returns:
        Parsed YAML structure. Empty YAML files return an empty dictionary.

    Raises:
        FileNotFoundError: If `yaml_filename` does not exist.
    """

    path = Path(yaml_filename)
    if not path.is_file():
        raise FileNotFoundError(f"YAML file not found: {yaml_filename}")
    with path.open("rb") as file_obj:
        return yaml.safe_load(file_obj) or {}


def iter_active_elements(run_vals: Any) -> Iterable[ElementBars]:
    """Iterate through active elements and yield timeline segments.

    Args:
        run_vals: Parsed performance YAML structure.

    Yields:
        `(label, segments)` pairs where each segment is `(start, duration)`.
    """

    stack: List[Tuple[Tuple[str, ...], Any]] = [((), run_vals)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            active_ranges = value.get("active_cycles")
            if isinstance(active_ranges, Sequence):
                segments: List[Segment] = []
                for range_pair in active_ranges:
                    if (
                        isinstance(range_pair, Sequence)
                        and len(range_pair) == 2
                        and all(isinstance(x, (int, float)) for x in range_pair)
                    ):
                        start, stop = float(range_pair[0]), float(range_pair[1])
                        if stop > start:
                            segments.append((start, stop - start))
                if segments:
                    label = ".".join(path) if path else "root"
                    yield (label, segments)
            for key, nested in value.items():
                if isinstance(nested, (dict, list)):
                    stack.append((path + (str(key),), nested))
        elif isinstance(value, list):
            for idx, nested in enumerate(value):
                if isinstance(nested, (dict, list)):
                    stack.append((path + (str(idx),), nested))
