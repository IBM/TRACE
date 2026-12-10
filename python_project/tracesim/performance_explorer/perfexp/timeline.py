# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Element activity timeline plotting.

This module builds the resource activity timeline used both as a static SVG and
as the clickable companion figure for the interactive GUI.
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .models import ElementBars
from .style import generate_n_colors


def create_elements_figure(
    elements: Sequence[ElementBars],
) -> Tuple[Figure, Axes, List[Dict[str, Any]]]:
    """Create an element activity figure.

    Args:
        elements: Timeline entries as `(label, segments)` pairs.

    Returns:
        Matplotlib figure, axes, and per-bar hit-test metadata for GUI clicks.
    """

    num_elements = len(elements)
    bar_height = 0.8
    margin = 0.2
    height_per_element = 0.6
    fig_width = 12
    fig_height = max(4.0, height_per_element * num_elements)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    max_font = 14
    min_font = 6
    font_size = max(min_font, min(max_font, max_font * (10 / num_elements if num_elements else 1)))
    mpl.rcParams.update({"font.size": font_size})

    colors = generate_n_colors(max(num_elements, 1))
    y_ticks: List[float] = []
    labels: List[str] = []
    metadata: List[Dict[str, Any]] = []

    for idx, (label, segments) in enumerate(elements):
        valid_segments = [(start, duration) for start, duration in segments if duration > 0]
        if not valid_segments:
            continue
        span_segments = [(start, start + duration) for start, duration in valid_segments]
        ax.broken_barh(
            valid_segments,
            (idx, bar_height),
            facecolors=colors[idx % len(colors)],
            edgecolors="black",
            linewidth=0.5,
        )
        for start, duration in valid_segments:
            end = start + duration
            ax.vlines(
                end,
                idx - margin,
                idx + bar_height + margin,
                color="black",
                linewidth=0.5,
            )
        y_ticks.append(idx + bar_height / 2)
        labels.append(label)
        metadata.append(
            {
                "label": label,
                "y_min": idx,
                "y_max": idx + bar_height,
                "segments": span_segments,
            }
        )

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Time")
    ax.set_ylabel("Element")
    ax.set_ylim(-margin, num_elements + bar_height)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    return fig, ax, metadata


def plot_elements(elements: Sequence[ElementBars], output_path: Path) -> None:
    """Save the active-element timeline as an SVG file.

    Args:
        elements: Timeline entries as `(label, segments)` pairs.
        output_path: Destination SVG path.
    """

    if not elements:
        print("No elements found to plot.")
        return

    fig, _, _ = create_elements_figure(elements)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="svg")
    plt.close(fig)
