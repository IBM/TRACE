# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Step-series construction and energy math helpers.

This module converts sparse timestamp delta events into step series and
computes integrals, point values, and power conversions used by plots and CSV
exports.
"""

from bisect import bisect_right
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .models import EnergySeries


def build_energy_series(
    energy_events: Dict[float, float],
    bounds: Tuple[Optional[float], Optional[float]],
    extra_times: Optional[Sequence[float]] = None,
) -> EnergySeries:
    """Convert sparse energy deltas into a step-friendly cumulative series.

    Args:
        energy_events: Mapping from timestamp to energy delta.
        bounds: Optional `(start, stop)` timeline bounds.
        extra_times: Additional timestamps to include for alignment.

    Returns:
        Step-compatible cumulative :class:`EnergySeries`.
    """

    augmented_events = dict(energy_events)
    start, stop = bounds
    if start is not None:
        augmented_events.setdefault(start, 0.0)
    if stop is not None:
        augmented_events.setdefault(stop, 0.0)
    if extra_times:
        for time in extra_times:
            augmented_events.setdefault(time, 0.0)

    sorted_times = sorted(augmented_events)
    if not sorted_times:
        start = 0.0 if start is None else start
        stop = start + 1.0 if stop is None or stop <= start else stop
        sorted_times = [start, stop]
        augmented_events = {time: 0.0 for time in sorted_times}

    times: List[float] = []
    values: List[float] = []
    current = 0.0
    for time in sorted_times:
        delta = augmented_events.get(time, 0.0)
        times.append(time)
        values.append(current)
        current += delta
        times.append(time)
        values.append(current)

    return EnergySeries(times=times, values=values)


def merge_event_maps(*event_maps: Dict[float, float]) -> Dict[float, float]:
    """Merge energy event maps.

    Args:
        *event_maps: Sparse timestamp-to-delta mappings.

    Returns:
        Aggregated event mapping with zero deltas omitted.
    """

    merged: Dict[float, float] = {}
    for event_map in event_maps:
        for time, delta in event_map.items():
            if delta == 0.0:
                continue
            merged[time] = merged.get(time, 0.0) + delta
    return merged


def series_with_offset(series: EnergySeries, offset: float) -> EnergySeries:
    """Shift every value in a series by a constant.

    Args:
        series: Source energy series.
        offset: Value added to each sample.

    Returns:
        New :class:`EnergySeries` with copied times and shifted values.
    """

    return EnergySeries(
        times=list(series.times), values=[value + offset for value in series.values]
    )


def series_saved(static_total: float, series: EnergySeries) -> EnergySeries:
    """Compute static energy saved by power gating.

    Args:
        static_total: Total gatable static energy.
        series: Active gated-static series.

    Returns:
        New series containing `static_total - active_value` at each timestamp.
    """

    return EnergySeries(
        times=list(series.times), values=[static_total - value for value in series.values]
    )


def iter_series_segments(series: EnergySeries) -> Iterable[Tuple[float, float, float]]:
    """Iterate through non-empty constant-value series segments.

    Args:
        series: Step-wise energy series.

    Yields:
        `(start, end, value)` segments.
    """

    if not series.times or len(series.times) < 2:
        return
    for idx in range(len(series.times) - 1):
        start = series.times[idx]
        end = series.times[idx + 1]
        if end <= start:
            continue
        value = series.values[idx + 1]
        yield (start, end, value)


def integrate_series(series: EnergySeries) -> float:
    """Integrate a step series across its full time axis.

    Args:
        series: Step-wise energy series.

    Returns:
        Definite integral of `value * duration`.
    """

    total = 0.0
    for start, end, value in iter_series_segments(series):
        total += value * (end - start)
    return total


def integrated_value_at(series: EnergySeries, timestamp: float) -> float:
    """Integrate a step series up to a timestamp.

    Args:
        series: Step-wise energy series.
        timestamp: End timestamp for the integration.

    Returns:
        Integral from the series start through `timestamp`.
    """

    total = 0.0
    for start, end, value in iter_series_segments(series):
        if timestamp <= start:
            break
        segment_end = min(end, timestamp)
        if segment_end <= start:
            continue
        total += value * (segment_end - start)
        if timestamp < end:
            break
    return total


def integrated_value_between(series: EnergySeries, start: float, end: float) -> float:
    """Integrate a step series between two timestamps.

    Args:
        series: Step-wise energy series.
        start: First timestamp of the integration window.
        end: Second timestamp of the integration window.

    Returns:
        Definite integral over the sorted `[start, end]` window.
    """

    if not series.times or start == end:
        return 0.0
    window_start = min(start, end)
    window_end = max(start, end)

    total = 0.0
    for seg_start, seg_end, value in iter_series_segments(series):
        if seg_end <= window_start:
            continue
        if seg_start >= window_end:
            break
        overlap_start = max(seg_start, window_start)
        overlap_end = min(seg_end, window_end)
        if overlap_end <= overlap_start:
            continue
        total += value * (overlap_end - overlap_start)
    return total


def value_at_time(series: EnergySeries, timestamp: float) -> float:
    """Return the step value active at a timestamp.

    Args:
        series: Step-wise energy series.
        timestamp: Timestamp to sample.

    Returns:
        Series value at `timestamp`, or 0.0 for an empty series.
    """

    if not series.times or not series.values:
        return 0.0
    idx = bisect_right(series.times, timestamp) - 1
    if idx < 0:
        return series.values[0]
    if idx >= len(series.values):
        return series.values[-1]
    return series.values[idx]


def power_from_energy(energy_nj: float, window_ns: float = 1.0) -> float:
    """Convert energy over time to average power.

    Args:
        energy_nj: Energy in nanojoules.
        window_ns: Time window in nanoseconds. Defaults to 1.0.

    Returns:
        Average power in milliwatts. Returns 0.0 for non-positive windows.
    """

    if window_ns <= 0.0:
        return 0.0
    watts = energy_nj / window_ns
    return watts * 1_000.0


def time_weighted_average(series: EnergySeries) -> float:
    """Compute the time-weighted average of a step series.

    Args:
        series: Step-wise energy series.

    Returns:
        Time-weighted average value, or 0.0 for zero total duration.
    """

    numerator = 0.0
    denominator = 0.0
    for start, end, value in iter_series_segments(series):
        duration = end - start
        numerator += value * duration
        denominator += duration
    if denominator == 0.0:
        return 0.0
    return numerator / denominator
