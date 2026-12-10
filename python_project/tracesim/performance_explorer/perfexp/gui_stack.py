# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Stackplot and hierarchy helpers for the interactive GUI.

This module contains mixin methods for building stacked area overlays and
hierarchical pie slices from the current energy snapshot.
"""

from bisect import bisect_right
from typing import Dict, List, Sequence, Tuple

from .models import PathKey
from .ranges import path_starts_with, path_strictly_starts_with


class StackMixin:
    """Helpers for stackplot series and hierarchical pie slices.

    Note:
        This mixin expects snapshot and plotting state initialized by
        :class:`perfexp.gui.EnergyExplorerGui`.
    """

    def snapshot_at_time(self, time: float) -> Dict[PathKey, float]:
        """Return the filtered snapshot active at a timestamp.

        Args:
            time: Timestamp to sample.

        Returns:
            Filtered energy snapshot, or an empty dictionary if none exists.
        """

        idx = bisect_right(self.breakdown_times, time) - 1
        if idx < 0 or idx >= len(self.breakdown_snapshots):
            return {}
        return self.filtered_snapshot(self.breakdown_snapshots[idx][1])

    def slice_value_from_snapshot(self, snapshot: Dict[PathKey, float], focus: PathKey) -> float:
        """Sum all snapshot values under a focused path.

        Args:
            snapshot: Energy snapshot keyed by hierarchy path.
            focus: Parent path to aggregate.

        Returns:
            Sum of positive values under `focus`.
        """

        total = 0.0
        for path, value in snapshot.items():
            if value <= 0.0:
                continue
            if path_starts_with(path, focus):
                total += value
        return total

    def build_slice_series(
        self, paths: Sequence[PathKey], times: Sequence[float]
    ) -> List[List[float]]:
        """Build y-series values for stackplot slices.

        Args:
            paths: Hierarchy paths to render as stackplot layers.
            times: Timestamps to sample.

        Returns:
            One value list per path, aligned with `times`.
        """

        series: List[List[float]] = []
        marker_window = self.get_marker_window()
        for path in paths:
            values: List[float] = []
            for time in times:
                if marker_window and (time < marker_window[0] or time > marker_window[1]):
                    values.append(0.0)
                else:
                    snapshot = self.snapshot_at_time(time)
                    if not snapshot:
                        values.append(0.0)
                        continue
                    values.append(self.slice_value_from_snapshot(snapshot, path))
            series.append(values)
        return series

    def update_stackplot(
        self, slice_defs: Sequence[Tuple[PathKey, float]], colors: Sequence
    ) -> None:
        """Refresh the stacked energy overlay on the total-energy axis.

        Args:
            slice_defs: Slice paths and values currently shown in the pie.
            colors: Colors aligned with `slice_defs`.
        """

        for poly in self.stack_collections:
            poly.remove()
        self.stack_collections = []
        if not slice_defs or not self.base_stack_times:
            self.fig.canvas.draw_idle()
            return
        times = self.base_stack_times
        marker_window = self.get_marker_window()
        if marker_window:
            times = sorted((*times, marker_window[0], marker_window[1]))
        if len(times) < 2:
            self.fig.canvas.draw_idle()
            return
        paths = [path for path, _ in slice_defs]
        y_series = self.build_slice_series(paths, times)
        if not any(any(values) for values in y_series):
            self.fig.canvas.draw_idle()
            return
        self.stack_collections = self.ax_total.stackplot(
            times,
            *y_series,
            colors=colors,
            alpha=0.35,
            step="post",
            linewidth=0.0,
            zorder=1,
        )
        self.cursor_line_total.set_zorder(4)
        self.fig.canvas.draw_idle()

    def build_children_breakdown(
        self,
        snapshot: Dict[PathKey, float],
        focus: PathKey,
    ) -> List[Tuple[PathKey, float]]:
        """Accumulate immediate children underneath `focus` for pie slices.

        Args:
            snapshot: Energy snapshot keyed by hierarchy path.
            focus: Parent path whose immediate children should be aggregated.

        Returns:
            Child paths and values sorted by descending energy.
        """

        totals: Dict[PathKey, float] = {}
        focus_len = len(focus)
        for path, energy in snapshot.items():
            if energy <= 0.0 or not path_strictly_starts_with(path, focus):
                continue
            child_path = path[: focus_len + 1]
            totals[child_path] = totals.get(child_path, 0.0) + energy
        return sorted(totals.items(), key=lambda item: item[1], reverse=True)

    def build_display_slices(self, snapshot: Dict[PathKey, float]) -> List[Tuple[PathKey, float]]:
        """Flatten expanded hierarchy paths into renderable pie slices.

        Args:
            snapshot: Energy snapshot keyed by hierarchy path.

        Returns:
            Pie slice paths and values respecting the current expansion state.
        """

        slices: List[Tuple[PathKey, float]] = []

        def append_children(children: List[Tuple[PathKey, float]]) -> None:
            """Append children, expanding descendants when requested."""

            for child_path, energy in children:
                if child_path in self.expanded_paths:
                    grandchildren = self.build_children_breakdown(snapshot, child_path)
                    if grandchildren:
                        append_children(grandchildren)
                        continue
                slices.append((child_path, energy))

        append_children(self.build_children_breakdown(snapshot, ()))
        return slices

    def collapse_expansion(self, path: PathKey) -> None:
        """Collapse a path and its expanded descendants.

        Args:
            path: Hierarchy path to collapse.
        """

        if path in self.expanded_paths:
            self.expanded_paths.remove(path)
        descendants = [
            candidate
            for candidate in self.expanded_paths
            if path_strictly_starts_with(candidate, path)
        ]
        for candidate in descendants:
            self.expanded_paths.remove(candidate)

    def format_label(self, path: PathKey) -> str:
        """Format a hierarchy path for pie labels.

        Args:
            path: Hierarchy path to display.

        Returns:
            Last path component, or `"root"` for the root path.
        """

        return path[-1] if path else "root"
