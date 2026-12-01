# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Time range and hierarchy path helpers.

This module normalizes active-cycle ranges from performance YAML data and
provides tuple-path predicates used by GUI filtering and hierarchy drill-down.
"""

from typing import Any, List, Sequence, Set, Tuple

from .models import PathKey


def iter_time_ranges(active_ranges: Any) -> List[Tuple[float, float]]:
    """Normalize active range definitions into concrete start/stop tuples.

    Args:
        active_ranges: Raw `active_cycles` value from the performance YAML.

    Returns:
        Valid `(start, stop)` intervals with `stop > start`.
    """

    normalized: List[Tuple[float, float]] = []
    if not isinstance(active_ranges, Sequence) or isinstance(active_ranges, (str, bytes)):
        return normalized
    for range_pair in active_ranges:
        if (
            isinstance(range_pair, Sequence)
            and not isinstance(range_pair, (str, bytes))
            and len(range_pair) == 2
            and all(isinstance(x, (int, float)) for x in range_pair)
        ):
            start = float(range_pair[0])
            stop = float(range_pair[1])
            if stop > start:
                normalized.append((start, stop))
    return normalized


def merge_time_ranges(ranges: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping time intervals.

    Args:
        ranges: Time intervals as `(start, stop)` pairs.

    Returns:
        Sorted non-overlapping intervals covering the same time span.
    """

    if not ranges:
        return []
    sorted_ranges = sorted(ranges)
    merged: List[Tuple[float, float]] = []
    current_start, current_end = sorted_ranges[0]

    for start, end in sorted_ranges[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        merged.append((current_start, current_end))
        current_start, current_end = start, end

    merged.append((current_start, current_end))
    return merged


def path_starts_with(path: PathKey, prefix: PathKey) -> bool:
    """Check whether a path starts with a prefix.

    Args:
        path: Full hierarchy path.
        prefix: Candidate prefix path.

    Returns:
        True when `path` begins with `prefix`.
    """

    return len(path) >= len(prefix) and path[: len(prefix)] == prefix


def path_strictly_starts_with(path: PathKey, prefix: PathKey) -> bool:
    """Check whether a path is a descendant of a prefix.

    Args:
        path: Full hierarchy path.
        prefix: Candidate ancestor path.

    Returns:
        True when `path` starts with `prefix` and is longer than `prefix`.
    """

    return len(path) > len(prefix) and path[: len(prefix)] == prefix


def is_path_excluded(path: PathKey, excluded_paths: Set[PathKey]) -> bool:
    """Check whether a path is removed by an exclusion set.

    Args:
        path: Full hierarchy path.
        excluded_paths: Paths whose descendants should be hidden.

    Returns:
        True when `path` starts with any excluded path.
    """

    return any(path_starts_with(path, excluded) for excluded in excluded_paths)
