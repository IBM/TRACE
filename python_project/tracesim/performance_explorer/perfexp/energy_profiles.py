# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Energy event collection and profile construction.

This module traverses parsed performance YAML data and builds aligned static,
total, and saved energy step series.
"""

from typing import Any, Dict, List, Optional, Tuple

from .energy_series import (
    build_energy_series,
    merge_event_maps,
    series_saved,
    series_with_offset,
)
from .models import EnergyProfiles
from .ranges import iter_time_ranges, merge_time_ranges


def collect_energy_events(
    run_vals: Any,
) -> Tuple[
    Dict[float, float],
    Dict[float, float],
    float,
    float,
    Tuple[Optional[float], Optional[float]],
]:
    """Collect dynamic and gated-static event maps from performance data.

    Args:
        run_vals: Parsed performance YAML structure.

    Returns:
        Dynamic event map, gated static event map, always-on static energy,
        total gatable static energy, and observed time bounds.
    """

    dynamic_events: Dict[float, float] = {}
    static_gated_events: Dict[float, float] = {}
    static_always_on = 0.0
    static_gated_total = 0.0
    min_time: Optional[float] = None
    max_time: Optional[float] = None
    stack: List[Any] = [run_vals]

    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            active_ranges = iter_time_ranges(value.get("active_cycles"))
            merged_ranges = merge_time_ranges(active_ranges)
            dynamic_energy = value.get("dynamic_energy")
            static_energy = value.get("static_energy")
            gatable = bool(value.get("gatable"))

            if isinstance(static_energy, (int, float)):
                static_val = float(static_energy)
                if gatable:
                    static_gated_total += static_val
                else:
                    static_always_on += static_val

            if merged_ranges:
                for start, stop in merged_ranges:
                    min_time = start if min_time is None else min(min_time, start)
                    max_time = stop if max_time is None else max(max_time, stop)

                if isinstance(dynamic_energy, (int, float)):
                    dyn_val = float(dynamic_energy)
                    if dyn_val != 0.0:
                        for start, stop in merged_ranges:
                            dynamic_events[start] = dynamic_events.get(start, 0.0) + dyn_val
                            dynamic_events[stop] = dynamic_events.get(stop, 0.0) - dyn_val

                if isinstance(static_energy, (int, float)) and gatable:
                    static_val = float(static_energy)
                    if static_val != 0.0:
                        for start, stop in merged_ranges:
                            static_gated_events[start] = (
                                static_gated_events.get(start, 0.0) + static_val
                            )
                            static_gated_events[stop] = (
                                static_gated_events.get(stop, 0.0) - static_val
                            )

            for nested in value.values():
                if isinstance(nested, (dict, list)):
                    stack.append(nested)
        elif isinstance(value, list):
            for nested in value:
                if isinstance(nested, (dict, list)):
                    stack.append(nested)

    return (
        dynamic_events,
        static_gated_events,
        static_always_on,
        static_gated_total,
        (min_time, max_time),
    )


def build_energy_profiles(run_vals: Any) -> EnergyProfiles:
    """Create aligned energy profiles for plotting and export.

    Args:
        run_vals: Parsed performance YAML structure.

    Returns:
        :class:`EnergyProfiles` containing static, total, and saved series.
    """

    dynamic_events, static_events, static_always_on, static_gated_total, bounds = (
        collect_energy_events(run_vals)
    )
    dynamic_events = {time: delta for time, delta in dynamic_events.items() if delta}
    static_events = {time: delta for time, delta in static_events.items() if delta}

    static_series_raw = build_energy_series(
        static_events, bounds, extra_times=list(dynamic_events.keys())
    )
    static_series = series_with_offset(static_series_raw, static_always_on)

    combined_events = merge_event_maps(static_events, dynamic_events)
    total_series_raw = build_energy_series(
        combined_events, bounds, extra_times=list(dynamic_events.keys())
    )
    total_series = series_with_offset(total_series_raw, static_always_on)
    saved_series = series_saved(static_gated_total, static_series_raw)

    return EnergyProfiles(
        static=static_series,
        total=total_series,
        saved=saved_series,
        dynamic_events=dynamic_events,
        static_events=static_events,
        static_always_on=static_always_on,
        static_gated_total=static_gated_total,
        bounds=bounds,
    )
