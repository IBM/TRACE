# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Hierarchy-aware energy breakdown aggregation.

This module builds per-time energy snapshots and integrates them across a
window so the GUI pie chart can show top-level and drill-down percentages.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .models import PathKey
from .ranges import is_path_excluded, iter_time_ranges, merge_time_ranges


def build_breakdown_snapshots(
    run_vals: Any,
) -> Tuple[List[float], List[Tuple[float, Dict[PathKey, float]]]]:
    """Build per-time energy breakdown snapshots for the GUI pie chart.

    Args:
        run_vals: Parsed performance YAML structure.

    Returns:
        Snapshot timestamps and `(timestamp, path_to_energy)` snapshots.
    """

    breakdown_events: Dict[float, List[Tuple[PathKey, float]]] = {}
    always_on_statics: Dict[PathKey, float] = {}
    stack: List[Tuple[PathKey, Any]] = [((), run_vals)]

    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            active_ranges = iter_time_ranges(value.get("active_cycles"))
            merged_ranges = merge_time_ranges(active_ranges)
            dynamic_energy = value.get("dynamic_energy")
            static_energy = value.get("static_energy")
            gatable = bool(value.get("gatable"))

            if merged_ranges and isinstance(dynamic_energy, (int, float)):
                dyn_val = float(dynamic_energy)
                if dyn_val != 0.0:
                    for start, stop in merged_ranges:
                        breakdown_events.setdefault(start, []).append((path, dyn_val))
                        breakdown_events.setdefault(stop, []).append((path, -dyn_val))

            if merged_ranges and isinstance(static_energy, (int, float)) and gatable:
                static_val = float(static_energy)
                if static_val != 0.0:
                    for start, stop in merged_ranges:
                        breakdown_events.setdefault(start, []).append((path, static_val))
                        breakdown_events.setdefault(stop, []).append((path, -static_val))

            if isinstance(static_energy, (int, float)) and not gatable and static_energy != 0.0:
                always_on_statics[path] = always_on_statics.get(path, 0.0) + float(static_energy)

            for key, nested in value.items():
                if isinstance(nested, (dict, list)):
                    stack.append((path + (str(key),), nested))
        elif isinstance(value, list):
            for idx, nested in enumerate(value):
                if isinstance(nested, (dict, list)):
                    stack.append((path + (str(idx),), nested))

    breakdown_times_sorted = sorted(breakdown_events)
    active_breakdown: Dict[PathKey, float] = {}
    snapshots: List[Tuple[float, Dict[PathKey, float]]] = []
    epsilon = 1e-12
    previous_snapshot: Optional[Dict[PathKey, float]] = None

    for time in breakdown_times_sorted:
        for path, delta in breakdown_events[time]:
            new_total = active_breakdown.get(path, 0.0) + delta
            if abs(new_total) <= epsilon:
                active_breakdown.pop(path, None)
            else:
                active_breakdown[path] = new_total

        snapshot = {path: value for path, value in active_breakdown.items() if value > 0.0}
        for path, energy in always_on_statics.items():
            snapshot[path] = snapshot.get(path, 0.0) + energy
        if previous_snapshot is None or snapshot != previous_snapshot:
            snapshots.append((time, snapshot))
            previous_snapshot = snapshot

    if not snapshots and always_on_statics:
        snapshots.append((0.0, dict(always_on_statics)))

    return [time for time, _ in snapshots], snapshots


def aggregate_snapshot_energy(
    snapshots: Sequence[Tuple[float, Dict[PathKey, float]]],
    bounds: Tuple[Optional[float], Optional[float]],
    window: Optional[Tuple[float, float]] = None,
    excluded_paths: Optional[Set[PathKey]] = None,
) -> Dict[PathKey, float]:
    """Integrate snapshot values over time to obtain total energy per element.

    Args:
        snapshots: Time-ordered energy snapshots.
        bounds: Overall `(start, stop)` timeline bounds.
        window: Optional integration window. Defaults to full bounds.
        excluded_paths: Hierarchy paths to omit with descendants.

    Returns:
        Integrated energy totals keyed by hierarchy path.
    """

    if not snapshots:
        return {}

    totals: Dict[PathKey, float] = defaultdict(float)
    bounds_start, bounds_end = bounds
    if window is not None:
        window_start, window_end = sorted(window)
    else:
        window_start = bounds_start if bounds_start is not None else snapshots[0][0]
        window_end = bounds_end if bounds_end is not None else snapshots[-1][0]

    for idx, (time, snapshot) in enumerate(snapshots):
        next_time = snapshots[idx + 1][0] if idx + 1 < len(snapshots) else bounds_end or time
        segment_start = max(time, window_start) if window_start is not None else time
        segment_end = min(next_time, window_end) if window_end is not None else next_time
        duration = max(0.0, segment_end - segment_start)
        if duration <= 0.0:
            continue
        for path, value in snapshot.items():
            if value <= 0.0:
                continue
            if excluded_paths and is_path_excluded(path, excluded_paths):
                continue
            totals[path] += value * duration

    return {path: total for path, total in totals.items() if total > 0.0}
