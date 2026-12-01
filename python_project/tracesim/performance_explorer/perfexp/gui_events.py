# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Matplotlib event handlers for the interactive GUI.

This module contains mixin methods that react to mouse clicks and synchronized
x-axis changes across the energy and element figures.
"""

from typing import Any, Optional

from matplotlib.axes import Axes

from .models import PathKey


class EventMixin:
    """Mouse and axis event handling for the GUI controller.

    Note:
        This mixin expects the axes, figure, marker, and snapshot attributes
        initialized by :class:`perfexp.gui.EnergyExplorerGui`.
    """

    def marker_time_from_element(self, event: Any) -> Optional[float]:
        """Find a marker timestamp from an element-timeline click.

        Args:
            event: Matplotlib mouse event.

        Returns:
            Start time for Shift-click, end time for Ctrl-click, or None when
            the click is not on an element segment.
        """

        if event.inaxes is not self.ax_elements:
            return None
        if event.xdata is None or event.ydata is None:
            return None
        key_lower = event.key.lower() if event.key else ""
        has_shift = "shift" in key_lower
        has_ctrl = "control" in key_lower or "ctrl" in key_lower
        if not has_shift and not has_ctrl:
            return None
        y_val = float(event.ydata)
        x_val = float(event.xdata)
        for info in self.element_hitboxes:
            if not (info["y_min"] <= y_val <= info["y_max"]):
                continue
            for start, end in info["segments"]:
                if start <= x_val <= end:
                    if has_shift:
                        return start
                    if has_ctrl:
                        return end
        return None

    def on_click(self, event: Any) -> None:
        """Handle interactions for both the timeline and pie chart.

        Args:
            event: Matplotlib mouse event.
        """

        key_lower = event.key.lower() if event.key else ""
        ctrl_down = "control" in key_lower or "ctrl" in key_lower

        if event.inaxes is None and event.button == 1:
            self.show_default_breakdown()
            return

        if (
            event.inaxes in (self.ax_total, self.ax_saved, self.ax_elements)
            and event.xdata is not None
            and event.button == 1
        ):
            marker_override = self.marker_time_from_element(event)
            marker_time = float(event.xdata)
            if marker_override is not None:
                marker_time = marker_override
            if self.handle_marker_click(marker_time, event.key):
                return
            self.select_time(float(event.xdata))
            return

        if event.inaxes is self.ax_pie and self.current_snapshot and self.current_wedges:
            clicked_path: Optional[PathKey] = None
            for wedge, path in self.current_wedges:
                if wedge.contains_point((event.x, event.y)):
                    clicked_path = path
                    break

            if clicked_path is None:
                if ctrl_down and self.excluded_paths:
                    self.excluded_paths.clear()
                    self.refresh_current_snapshot_from_raw()
                    self.apply_window_change()
                return
            target_path: Optional[PathKey] = None
            if event.button == 1 and ctrl_down:
                self.toggle_exclusion(clicked_path)
                return
            if event.button == 1:
                prospective = self.build_children_breakdown(self.current_snapshot, clicked_path)
                if not prospective:
                    return
                self.expanded_paths.add(clicked_path)
                self.refresh_pie()
            elif event.button == 3:
                if clicked_path in self.expanded_paths:
                    target_path = clicked_path
                else:
                    parent_path = clicked_path[:-1]
                    if parent_path in self.expanded_paths:
                        target_path = parent_path
            if target_path:
                self.collapse_expansion(target_path)
                self.refresh_pie()

    def handle_xlim_changed(self, axis: Axes) -> None:
        """Synchronize x-axis limits across all timeline axes.

        Args:
            axis: Matplotlib axes whose x-limits changed.
        """

        if self.syncing_xlim:
            return
        self.syncing_xlim = True
        try:
            new_xlim = axis.get_xlim()
            if axis is not self.ax_total:
                self.ax_total.set_xlim(new_xlim)
            if axis is not self.ax_saved:
                self.ax_saved.set_xlim(new_xlim)
            if axis is not self.ax_elements:
                self.ax_elements.set_xlim(new_xlim)
            self.update_view_state_from_xlim(self.ax_total.get_xlim())
        finally:
            self.syncing_xlim = False
            self.fig.canvas.draw_idle()
            self.elements_fig.canvas.draw_idle()
