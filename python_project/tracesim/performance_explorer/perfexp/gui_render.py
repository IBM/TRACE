# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pie chart rendering and time selection for the interactive GUI.

This module contains mixin methods that render empty states, pie charts, and
time-specific energy breakdowns for the interactive GUI.
"""

from bisect import bisect_right
from typing import Callable, Optional, Sequence

from .style import generate_n_colors, is_dark_color


class RenderMixin:
    """Rendering methods for the interactive GUI controller.

    Note:
        This mixin expects axes, figures, snapshots, and selection state
        initialized by :class:`perfexp.gui.EnergyExplorerGui`.
    """

    def show_empty_message(self, message: str) -> None:
        """Clear the pie chart and replace it with a status label.

        Args:
            message: Text to display in the pie-chart area.
        """

        self.clear_selection_stats()
        self.hide_cursor_lines()
        self.ax_pie.cla()
        self.ax_pie.axis("off")
        self.ax_pie.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=self.ax_pie.transAxes,
            wrap=True,
        )
        self.render_summary_text()
        self.current_wedges = []
        self.current_snapshot = None
        self.current_snapshot_raw = None
        self.fig.canvas.draw_idle()
        self.elements_fig.canvas.draw_idle()

    def make_autopct(self, values: Sequence[float]) -> Callable[[float], str]:
        """Create a Matplotlib pie autopct formatter.

        Args:
            values: Slice values used to compute absolute labels.

        Returns:
            Formatter that converts percentages to `"value (pct%)"` labels.
        """

        total = sum(values)
        if total <= 0.0:
            return lambda _: ""

        def autopct(pct: float) -> str:
            """Format one pie-slice percentage as value and percent text."""

            value = pct * total / 100.0
            return f"{value:.3g} ({pct:.1f}%)"

        return autopct

    def refresh_pie(self) -> None:
        """Redraw the pie chart for the current snapshot state."""

        if not self.current_snapshot:
            self.update_stackplot([], [])
            self.show_empty_message("No energy data available for this view.")
            return

        slices = self.build_display_slices(self.current_snapshot)
        slices = [(path, energy) for path, energy in slices if energy > 0.0]
        if not slices:
            self.update_stackplot([], [])
            self.show_empty_message("No breakdown available for this view.")
            return

        total_energy = sum(energy for _, energy in slices)
        if total_energy <= 0.0:
            self.update_stackplot([], [])
            self.show_empty_message("No breakdown available for this view.")
            return
        min_slice_energy = (
            total_energy * 0
        )  # Can be used to filter small slices TODO: make more robust
        slices = [(path, energy) for path, energy in slices if energy >= min_slice_energy]
        if not slices:
            self.update_stackplot([], [])
            self.show_empty_message("No breakdown available for this view.")
            return
        slices.sort(key=lambda item: item[1], reverse=True)
        colors = generate_n_colors(len(slices))
        self.update_stackplot(slices, colors)

        sizes = [energy for _, energy in slices]
        labels = [self.format_label(path) for path, _ in slices]
        self.ax_pie.cla()
        result = self.ax_pie.pie(
            sizes,
            labels=labels,
            autopct=self.make_autopct(sizes),
            startangle=90,
            colors=colors,
        )
        if len(result) == 3:
            wedges, _, autotexts = result
        else:
            wedges, _ = result
            autotexts = []
        for wedge, autotext in zip(wedges, autotexts, strict=False):
            facecolor = wedge.get_facecolor()
            autotext.set_color("white" if is_dark_color(facecolor) else "black")
        self.current_wedges = list(zip(wedges, [path for path, _ in slices], strict=False))
        if self.is_default_view:
            header = "Total energy breakdown"
        else:
            time_label = f"{self.current_time:.3f}" if self.current_time is not None else "?"
            header = f"Energy breakdown @ t={time_label} nS"
        self.ax_pie.text(
            0.5,
            self.HEADER_TEXT_Y,
            header,
            ha="center",
            va="bottom",
            transform=self.ax_pie.transAxes,
        )
        if self.status_message:
            self.ax_pie.text(
                0.5,
                self.STATUS_TEXT_Y,
                self.status_message,
                ha="center",
                va="bottom",
                transform=self.ax_pie.transAxes,
                wrap=True,
            )
        self.ax_pie.axis("equal")
        self.render_summary_text()
        self.fig.canvas.draw_idle()

    def show_default_breakdown(
        self, reason: Optional[str] = None, *, preserve_markers: bool = False
    ) -> None:
        """Display the integrated total-energy breakdown.

        Args:
            reason: Optional status message explaining why the default view is
                shown.
            preserve_markers: Whether blue/green window markers should remain.
        """

        self.expanded_paths.clear()
        self.current_time = None
        self.clear_selection_stats()
        self.hide_cursor_lines()
        if not preserve_markers:
            self.clear_auxiliary_markers()
        self.update_elements_title()
        self.is_default_view = True
        self.status_message = reason or ""
        self.update_view_state_from_xlim(self.ax_total.get_xlim(), refresh=False)
        self.current_snapshot = self.default_snapshot if self.default_snapshot else None
        self.current_snapshot_raw = dict(self.current_snapshot) if self.current_snapshot else None
        if self.current_snapshot:
            self.refresh_pie()
        else:
            self.show_empty_message("No energy data available for this view.")
        self.fig.canvas.draw_idle()
        self.elements_fig.canvas.draw_idle()

    def update_cursor_lines(self, time: float) -> None:
        """Move the red cursor lines to a selected timestamp.

        Args:
            time: Timestamp to mark on all timeline axes.
        """

        for line in self.cursor_lines:
            line.set_xdata([time, time])
            line.set_visible(True)
            line.set_zorder(4)

    def select_time(self, time: float) -> None:
        """Update selection state based on the chosen timestamp.

        Args:
            time: Timestamp selected from a timeline axis.
        """

        idx = bisect_right(self.breakdown_times, time) - 1
        if idx < 0 or idx >= len(self.breakdown_snapshots):
            reason = f"No energy active at t={time:.3f} nS; showing total energy breakdown."
            self.show_default_breakdown(reason)
            return

        _, snapshot = self.breakdown_snapshots[idx]
        self.expanded_paths.clear()
        self.current_time = time
        self.is_default_view = False
        self.status_message = ""
        self.update_selection_stats(time)
        self.update_cursor_lines(time)
        self.update_elements_title()
        self.fig.canvas.draw_idle()

        if not snapshot:
            self.current_snapshot = None
            self.current_snapshot_raw = None
            self.current_wedges = []
            message = f"No energy active at t={time:.3f} nS."
            self.update_stackplot([], [])
            self.ax_pie.cla()
            self.ax_pie.axis("off")
            self.ax_pie.text(
                0.5,
                self.HEADER_TEXT_Y,
                f"Energy breakdown @ t={time:.3f} nS",
                ha="center",
                va="bottom",
                transform=self.ax_pie.transAxes,
            )
            self.ax_pie.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                transform=self.ax_pie.transAxes,
                wrap=True,
            )
            self.render_summary_text()
            self.fig.canvas.draw_idle()
            self.elements_fig.canvas.draw_idle()
            return

        self.current_snapshot_raw = snapshot
        self.current_snapshot = self.filtered_snapshot(snapshot)
        self.refresh_pie()
        self.elements_fig.canvas.draw_idle()
