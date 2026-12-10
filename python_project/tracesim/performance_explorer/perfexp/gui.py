# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Interactive energy explorer GUI.

This module assembles the Matplotlib figures, axes, state, and mixin behavior
used to explore total energy, saved static energy, element activity, and
hierarchical pie-chart breakdowns.

The main entry points are:
    - :class:`EnergyExplorerGui`: Controller for the interactive figures.
    - :func:`show_summed_energy_gui`: Convenience wrapper used by the CLI.
"""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox

from .breakdown import build_breakdown_snapshots
from .gui_events import EventMixin
from .gui_render import RenderMixin
from .gui_stack import StackMixin
from .gui_window import WindowMixin
from .models import ElementBars, EnergyProfiles, PathKey
from .static_outputs import plot_step_series
from .timeline import create_elements_figure


class EnergyExplorerGui(EventMixin, RenderMixin, StackMixin, WindowMixin):
    """Controller for the interactive Matplotlib performance explorer.

    Attributes:
        run_vals: Parsed performance YAML structure.
        profiles: Precomputed energy profiles for line plots and summaries.
        elements: Active element timeline data.

    Note:
        The controller delegates event handling, rendering, stackplot logic,
        and marker-window state to mixin classes in sibling GUI modules.
    """

    SUMMARY_TEXT_Y = -0.18
    SELECTION_TEXT_Y = -0.05
    HEADER_TEXT_Y = 1.05
    STATUS_TEXT_Y = 1.12

    def __init__(
        self,
        run_vals: Any,
        profiles: EnergyProfiles,
        elements: Sequence[ElementBars],
    ) -> None:
        """Initialize figures, axes, and interactive GUI state.

        Args:
            run_vals: Parsed performance YAML structure.
            profiles: Energy profiles used for line plots and summaries.
            elements: Active element timeline entries.
        """

        self.run_vals = run_vals
        self.profiles = profiles
        self.elements = elements

        self.breakdown_times, self.breakdown_snapshots = build_breakdown_snapshots(run_vals)
        self.fig = plt.figure(figsize=(12, 9))
        gridspec = self.fig.add_gridspec(
            3,
            2,
            width_ratios=[2, 1],
            height_ratios=[2, 1, 0.18],
            hspace=0.35,
        )
        self.ax_total = self.fig.add_subplot(gridspec[0, 0])
        self.ax_saved = self.fig.add_subplot(gridspec[1, 0], sharex=self.ax_total)
        self.ax_textbox_row = self.fig.add_subplot(gridspec[2, 0])
        self.ax_textbox_row.set_axis_off()
        self.ax_pie = self.fig.add_subplot(gridspec[:, 1])
        self._setup_energy_axes()
        self._setup_element_axes()
        self._setup_state()

    def _setup_energy_axes(self) -> None:
        """Create the static, total, and saved energy line plots."""

        plot_step_series(self.ax_total, self.profiles.static, label="Static Energy", linestyle="--")
        plot_step_series(self.ax_total, self.profiles.total, label="Static + Dynamic Energy")
        self.ax_total.set_ylabel("Summed Energy (nJ)")
        self.ax_total.grid(True, linestyle="--", alpha=0.5)
        self.ax_total.legend(loc="upper left")
        self.ax_total.tick_params(labelbottom=False)
        for line in self.ax_total.lines:
            line.set_zorder(2)

        plot_step_series(
            self.ax_saved,
            self.profiles.saved,
            label="Gated Static Energy Saved",
            color="tab:green",
        )
        self.ax_saved.set_xlabel("Time (nS)")
        self.ax_saved.set_ylabel("Saved Static Energy (nJ)")
        self.ax_saved.grid(True, linestyle="--", alpha=0.5)
        self.ax_saved.legend()

    def _setup_element_axes(self) -> None:
        """Create the companion element activity timeline figure."""

        self.elements_fig, self.ax_elements, self.element_hitboxes = create_elements_figure(
            self.elements
        )
        self.element_title_base = "Element Activity Timeline"
        self.ax_elements.set_title(self.element_title_base)
        self.elements_fig.tight_layout()

    def _setup_state(self) -> None:
        """Initialize cursor markers, selection state, and stackplot state."""

        self.cursor_line_total = self.ax_total.axvline(
            0.0, color="tab:red", linestyle="--", alpha=0.7
        )
        self.cursor_line_saved = self.ax_saved.axvline(
            0.0, color="tab:red", linestyle="--", alpha=0.5
        )
        self.cursor_line_elements = self.ax_elements.axvline(
            0.0, color="tab:red", linestyle="--", alpha=0.7
        )
        self.cursor_lines = [
            self.cursor_line_total,
            self.cursor_line_saved,
            self.cursor_line_elements,
        ]
        self.blue_cursor_lines = self._make_marker_lines("tab:blue")
        self.green_cursor_lines = self._make_marker_lines("tab:green")
        for line in self.cursor_lines + self.blue_cursor_lines + self.green_cursor_lines:
            line.set_visible(False)

        initial_xlim = self.ax_total.get_xlim()
        self.ax_elements.set_xlim(initial_xlim)
        self.initial_xlim = initial_xlim

        self.default_snapshot: Dict[PathKey, float] = {}
        self.current_snapshot: Optional[Dict[PathKey, float]] = None
        self.current_time: Optional[float] = None
        self.current_wedges: List[Tuple[Any, PathKey]] = []
        self.expanded_paths: Set[PathKey] = set()
        self.blue_time: Optional[float] = None
        self.green_time: Optional[float] = None
        self.is_default_view = True
        self.status_message = ""
        self.summary_label = ""
        self.selection_stats_label = ""
        self.excluded_paths: Set[PathKey] = set()
        self.current_snapshot_raw: Optional[Dict[PathKey, float]] = None
        self.syncing_xlim = False

        bounds_start = self.profiles.bounds[0]
        bounds_end = self.profiles.bounds[1]
        if bounds_start is None:
            bounds_start = self.profiles.total.times[0] if self.profiles.total.times else 0.0
        if bounds_end is None:
            bounds_end = (
                self.profiles.total.times[-1] if self.profiles.total.times else bounds_start
            )
        self.bounds_start = bounds_start
        self.bounds_end = bounds_end
        self.base_stack_times = self._build_base_stack_times()
        self.stack_collections: List[Any] = []

    def _setup_marker_textboxes(self) -> None:
        """Create the blue/green marker TextBox widgets below the saved-energy plot."""

        row_pos = self.ax_textbox_row.get_position()
        gap = 0.02
        half_w = (row_pos.width - gap) / 2
        pad_v = row_pos.height * 0.05
        box_h = row_pos.height * 0.90

        blue_ax = self.fig.add_axes([row_pos.x0, row_pos.y0 + pad_v, half_w, box_h])
        green_ax = self.fig.add_axes([row_pos.x0 + half_w + gap, row_pos.y0 + pad_v, half_w, box_h])

        self._tb_blue = TextBox(blue_ax, "Blue marker (nS): ", initial="")
        self._tb_green = TextBox(green_ax, "Green marker (nS): ", initial="")

        self._tb_blue.on_submit(self._on_blue_textbox_submit)
        self._tb_green.on_submit(self._on_green_textbox_submit)

    def _parse_marker_input(self, text: str) -> Optional[float]:
        """Return a float from text input, or None when the input is blank/invalid.

        Args:
            text: Raw string entered in a TextBox.

        Returns:
            Parsed float, or None on empty or non-numeric input.
        """

        stripped = text.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None

    def _on_blue_textbox_submit(self, text: str) -> None:
        """Handle submission of the blue-marker text box.

        Args:
            text: Raw text entered by the user.
        """

        value = self._parse_marker_input(text)
        if value is None:
            self.blue_time = None
            self.hide_marker_lines(self.blue_cursor_lines)
        else:
            self.blue_time = value
            self.set_cursor_lines(self.blue_cursor_lines, value)
        self.apply_window_change()
        self.fig.canvas.draw_idle()
        self.elements_fig.canvas.draw_idle()
        self.update_elements_title()

    def _on_green_textbox_submit(self, text: str) -> None:
        """Handle submission of the green-marker text box.

        Args:
            text: Raw text entered by the user.
        """

        value = self._parse_marker_input(text)
        if value is None:
            self.green_time = None
            self.hide_marker_lines(self.green_cursor_lines)
        else:
            self.green_time = value
            self.set_cursor_lines(self.green_cursor_lines, value)
        self.apply_window_change()
        self.fig.canvas.draw_idle()
        self.elements_fig.canvas.draw_idle()
        self.update_elements_title()

    def _make_marker_lines(self, color: str) -> List[Any]:
        """Create synchronized marker lines across timeline axes.

        Args:
            color: Matplotlib color name for the marker lines.

        Returns:
            Marker line artists for total, saved, and element axes.
        """

        return [
            self.ax_total.axvline(0.0, color=color, linestyle=":", alpha=0.8),
            self.ax_saved.axvline(0.0, color=color, linestyle=":", alpha=0.8),
            self.ax_elements.axvline(0.0, color=color, linestyle=":", alpha=0.8),
        ]

    def _build_base_stack_times(self) -> List[float]:
        """Build timestamps used for stackplot sampling.

        Returns:
            Sorted unique timestamps from total-energy and breakdown data.
        """

        stack_times: List[float] = sorted(
            {
                *(float(time) for time in self.profiles.total.times),
                *self.breakdown_times,
            }
        )
        if self.bounds_start is not None:
            stack_times.append(self.bounds_start)
        if self.bounds_end is not None:
            stack_times.append(self.bounds_end)
        return sorted(set(stack_times))

    def show(self) -> None:
        """Connect event handlers and show the interactive figures."""

        self.update_view_state_from_xlim(self.initial_xlim, refresh=False)
        self.show_default_breakdown()
        self.ax_total.callbacks.connect("xlim_changed", self.handle_xlim_changed)
        self.ax_saved.callbacks.connect("xlim_changed", self.handle_xlim_changed)
        self.ax_elements.callbacks.connect("xlim_changed", self.handle_xlim_changed)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.elements_fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.subplots_adjust(bottom=0.22)
        self._setup_marker_textboxes()
        plt.show()


def show_summed_energy_gui(
    run_vals: Any, profiles: EnergyProfiles, elements: Sequence[ElementBars]
) -> None:
    """Display stacked energy timelines and the interactive breakdown GUI.

    Args:
        run_vals: Parsed performance YAML structure.
        profiles: Energy profiles to display.
        elements: Active element timeline entries.
    """

    has_any_energy = any(abs(value) > 0.0 for value in profiles.total.values)
    if not has_any_energy:
        print("No energy data found to plot.")
        return

    gui = EnergyExplorerGui(run_vals, profiles, elements)
    if not gui.breakdown_snapshots:
        print("No energy data found to plot.")
        return
    gui.show()
