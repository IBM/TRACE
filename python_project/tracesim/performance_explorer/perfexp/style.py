# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Matplotlib style and color helpers.

This module centralizes visual defaults used by both static plots and the
interactive GUI.

The main entry points are:
    - :func:`configure_matplotlib`: Apply global Matplotlib font settings.
    - :func:`generate_n_colors`: Build deterministic colormap samples.
    - :func:`is_dark_color`: Choose readable text color for pie labels.
"""

from typing import Any, List

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt


def configure_matplotlib() -> None:
    """Set global font sizes used by all plots."""

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 12,
            "figure.titlesize": 15,
        }
    )


def generate_n_colors(n: int, cmap_name: str = "viridis") -> List[Any]:
    """Return evenly spaced colors from a Matplotlib colormap.

    Args:
        n: Number of colors to return.
        cmap_name: Name of the Matplotlib colormap. Defaults to `"viridis"`.

    Returns:
        List of Matplotlib color values. Returns an empty list when `n <= 0`.
    """

    if n <= 0:
        return []
    cmap = plt.get_cmap(cmap_name)
    divisor = max(n - 1, 1)
    return [cmap(i / divisor) for i in range(n)]


def is_dark_color(color: Any, threshold: float = 0.45) -> bool:
    """Check whether a color is visually dark.

    Args:
        color: Matplotlib-compatible color specification.
        threshold: Luminance threshold below which a color is dark.

    Returns:
        True when the perceived luminance is below `threshold`.
    """

    try:
        r, g, b = mcolors.to_rgb(color)
    except ValueError:
        return False
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return luminance < threshold
