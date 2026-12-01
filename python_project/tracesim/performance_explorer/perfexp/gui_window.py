# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Interactive GUI state and window/marker helpers.

This module contains mixin methods for marker windows and path exclusions.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .breakdown import aggregate_snapshot_energy
from .energy_series import power_from_energy, value_at_time
from .models import PathKey
from .ranges import is_path_excluded, path_strictly_starts_with


class WindowMixin:
    """State helpers shared by the interactive GUI controller.

    Note:
        Requires state initialized by :class:`perfexp.gui.EnergyExplorerGui`.
    """

    def filtered_snapshot(self, snapshot: Dict[PathKey, float]) -> Dict[PathKey, float]:
        """Remove excluded hierarchy paths from a snapshot.

        Args:
            snapshot: Energy snapshot keyed by hierarchy path.

        Returns:
            Filtered snapshot with excluded paths and descendants omitted.
        """

        if not snapshot:
            return {}
        if not self.excluded_paths:
            return dict(snapshot)
        return {
            path: energy
            for path, energy in snapshot.items()
            if energy > 0.0 and not is_path_excluded(path, self.excluded_paths)
        }

    def refresh_current_snapshot_from_raw(self) -> None:
        """Rebuild the current filtered snapshot from the raw snapshot state."""
        if self.current_snapshot_raw is None:
            self.current_snapshot = None
            return
        self.current_snapshot = self.filtered_snapshot(self.current_snapshot_raw)
        if not self.current_snapshot:
            self.current_snapshot = None

    def toggle_exclusion(self, path: PathKey) -> None:
        """Toggle whether a hierarchy path is excluded from the GUI.

        Args:
            path: Hierarchy path to include or exclude.
        """

        if path in self.excluded_paths:
            self.excluded_paths.remove(path)
        else:
            self.excluded_paths.add(path)
            descendants = [
                candidate
                for candidate in self.excluded_paths
                if candidate != path and path_strictly_starts_with(candidate, path)
            ]
            for candidate in descendants:
                self.excluded_paths.discard(candidate)
        self.refresh_current_snapshot_from_raw()
        self.apply_window_change()

    def render_summary_text(self) -> None:
        """Render current summary and selection statistics below the pie chart."""
        self.ax_pie.text(
            0.5,
            self.SUMMARY_TEXT_Y,
            self.summary_label,
            ha="center",
            va="top",
            transform=self.ax_pie.transAxes,
            wrap=True,
        )
        if self.selection_stats_label:
            self.ax_pie.text(
                0.5,
                self.SELECTION_TEXT_Y,
                self.selection_stats_label,
                ha="center",
                va="top",
                transform=self.ax_pie.transAxes,
                wrap=True,
            )

    def clear_selection_stats(self) -> None:
        """Clear the selected-time statistics label."""
        self.selection_stats_label = ""

    def update_selection_stats(self, time: float) -> None:
        """Update selected-time energy and power statistics.

        Args:
            time: Timestamp selected in the GUI.
        """

        static_val = value_at_time(self.profiles.static, time)
        total_val = value_at_time(self.profiles.total, time)
        dynamic_val = total_val - static_val
        total_power_val = power_from_energy(static_val + dynamic_val)
        dynamic_power_val = power_from_energy(dynamic_val)
        self.selection_stats_label = (
            f"Selected @ t={time:.3f} nS\n"
            f"Static energy: {static_val:.6f} nJ\n"
            f"Dynamic energy: {dynamic_val:.6f} nJ\n"
            f"Dynamic power @ t: {dynamic_power_val:.6f} mW\n"
            f"Total power @ t: {total_power_val:.6f} mW"
        )

    def set_cursor_lines(self, lines: Sequence[Any], time: float) -> None:
        """Move and show a set of vertical cursor lines.

        Args:
            lines: Matplotlib line artists to update.
            time: Timestamp to mark.
        """

        for line in lines:
            line.set_xdata([time, time])
            line.set_visible(True)
            line.set_zorder(4)

    def hide_marker_lines(self, lines: Sequence[Any]) -> None:
        """Hide a set of vertical marker lines.

        Args:
            lines: Matplotlib line artists to hide.
        """

        for line in lines:
            line.set_visible(False)

    def clear_auxiliary_markers(self) -> None:
        """Clear the blue and green marker-window endpoints."""
        self.blue_time = None
        self.green_time = None
        self.hide_marker_lines(self.blue_cursor_lines)
        self.hide_marker_lines(self.green_cursor_lines)
        self.sync_textboxes()

    def sync_textboxes(self) -> None:
        """Push the current blue/green marker times into the text boxes.

        Called after any programmatic change to ``blue_time`` or ``green_time``
        so the input widgets always reflect the current state.
        """

        blue_text = f"{self.blue_time:.6g}" if self.blue_time is not None else ""
        green_text = f"{self.green_time:.6g}" if self.green_time is not None else ""
        if hasattr(self, "_tb_blue"):
            self._tb_blue.set_val(blue_text)
        if hasattr(self, "_tb_green"):
            self._tb_green.set_val(green_text)

    def get_marker_window(self) -> Optional[Tuple[float, float]]:
        """Return the active marker window if both endpoints are set.

        Returns:
            Sorted `(start, end)` marker window, or None.
        """

        if self.blue_time is None or self.green_time is None:
            return None
        start, end = sorted((self.blue_time, self.green_time))
        if abs(end - start) <= 1e-12:
            return None
        return (start, end)

    def update_elements_title(self) -> None:
        """Refresh the element timeline title with selection and delta text."""
        parts: List[str] = []
        if self.current_time is not None:
            parts.append(f"@ t={self.current_time:.3f} nS")
        if self.blue_time is not None and self.green_time is not None:
            delta = abs(self.blue_time - self.green_time)
            parts.append(f"delta={delta:.3f} nS")
        title = self.element_title_base
        if parts:
            title = f"{self.element_title_base} " + " ".join(parts)
        self.ax_elements.set_title(title)
        self.elements_fig.canvas.draw_idle()

    def hide_cursor_lines(self) -> None:
        """Hide the red selected-time cursor lines."""
        for line in self.cursor_lines:
            line.set_visible(False)

    def handle_marker_click(self, time: float, key: Optional[str]) -> bool:
        """Handle Shift/Ctrl clicks that set marker endpoints.

        Args:
            time: Timestamp selected by the click.
            key: Matplotlib key modifier string.

        Returns:
            True when a marker endpoint was updated.
        """

        key_lower = key.lower() if key else ""
        updated = False
        if "shift" in key_lower:
            self.blue_time = time
            self.set_cursor_lines(self.blue_cursor_lines, time)
            updated = True
        if "control" in key_lower or "ctrl" in key_lower:
            self.green_time = time
            self.set_cursor_lines(self.green_cursor_lines, time)
            updated = True
        if updated:
            self.sync_textboxes()
            self.apply_window_change()
            self.fig.canvas.draw_idle()
            self.elements_fig.canvas.draw_idle()
            self.update_elements_title()
        return updated

    def get_sorted_window(self, xlim: Tuple[float, float]) -> Tuple[float, float]:
        """Normalize an axis x-limit tuple to increasing order.

        Args:
            xlim: Raw Matplotlib x-axis limits.

        Returns:
            `(start, end)` with `start <= end`.
        """

        start, end = xlim
        return (start, end) if start <= end else (end, start)

    def update_summary_for_window(
        self, window_start: float, window_end: float, total_energy_window: float
    ) -> None:
        """Update the summary label for a visible or marked window.

        Args:
            window_start: Window start timestamp.
            window_end: Window end timestamp.
            total_energy_window: Integrated total energy over the window.
        """

        duration = max(0.0, window_end - window_start)
        avg_energy_window = total_energy_window / duration if duration > 0.0 else 0.0
        summary_power_window = power_from_energy(total_energy_window, duration)
        self.summary_label = (
            f"End latency: {duration:.3f} nS\n"
            f"Average energy: {avg_energy_window:.6f} nJ\n"
            f"Total energy: {total_energy_window:.6f} nJ\n"
            f"Average power: {summary_power_window:.6f} mW"
        )

    def recompute_default_snapshot(self, window_start: float, window_end: float) -> float:
        """Recompute integrated default pie data for a window.

        Args:
            window_start: Window start timestamp.
            window_end: Window end timestamp.

        Returns:
            Total integrated energy in the default snapshot.
        """

        self.default_snapshot = aggregate_snapshot_energy(
            self.breakdown_snapshots,
            self.profiles.bounds,
            (window_start, window_end),
            self.excluded_paths,
        )
        return sum(self.default_snapshot.values())

    def update_view_state_from_xlim(
        self, xlim: Tuple[float, float], *, refresh: bool = True
    ) -> None:
        """Refresh GUI state after x-limits or marker windows change.

        Args:
            xlim: Current x-axis limits.
            refresh: Whether to redraw the pie chart immediately.
        """

        marker_window = self.get_marker_window()
        if marker_window:
            window_start, window_end = marker_window
        else:
            window_start, window_end = self.get_sorted_window(xlim)
        total_energy_window = self.recompute_default_snapshot(window_start, window_end)
        self.update_summary_for_window(window_start, window_end, total_energy_window)
        if not refresh:
            return
        if not self.is_default_view:
            if self.current_time is not None and not (
                window_start <= self.current_time <= window_end
            ):
                preserve = marker_window is not None
                reason = (
                    f"Selection @ t={self.current_time:.3f} nS is outside the visible window "
                    f"[{window_start:.3f}, {window_end:.3f}] nS; showing integrated breakdown."
                )
                self.show_default_breakdown(reason, preserve_markers=preserve)
                return
            self.refresh_pie()
            return
        self.status_message = ""
        self.current_snapshot = self.default_snapshot if self.default_snapshot else None
        self.refresh_pie()

    def apply_window_change(self) -> None:
        """Apply the current total-energy x-axis limits to dependent GUI state."""
        self.update_view_state_from_xlim(self.ax_total.get_xlim())
