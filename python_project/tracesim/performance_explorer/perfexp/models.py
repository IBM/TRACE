# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared data models for performance explorer computations.

This module defines the type aliases and dataclasses passed between the
loader, plotting, CSV export, and interactive GUI modules.

The main entry points are:
    - :class:`EnergySeries`: Step-series time/value data.
    - :class:`EnergyProfiles`: Static, dynamic, and saved energy profiles.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Segment = Tuple[float, float]
ElementBars = Tuple[str, List[Segment]]
OrderRules = Sequence[str]
RenameRules = Dict[str, str]
ExcludeRules = Sequence[str]
PathKey = Tuple[str, ...]


@dataclass
class EnergySeries:
    """Container for a time/value step series.

    Attributes:
        times: X-axis timestamps for a step plot.
        values: Y-axis values aligned with `times`.
    """

    times: List[float]
    values: List[float]


@dataclass
class EnergyProfiles:
    """Grouped energy series used throughout the visualizations.

    Attributes:
        static: Static-energy step series, including always-on static energy.
        total: Static plus dynamic energy step series.
        saved: Static energy avoided through power gating.
        dynamic_events: Sparse timestamp-to-delta map for dynamic energy.
        static_events: Sparse timestamp-to-delta map for gated static energy.
        static_always_on: Sum of non-gatable static energy.
        static_gated_total: Sum of potentially gatable static energy.
        bounds: Earliest and latest observed timestamps.
    """

    static: EnergySeries
    total: EnergySeries
    saved: EnergySeries
    dynamic_events: Dict[float, float]
    static_events: Dict[float, float]
    static_always_on: float
    static_gated_total: float
    bounds: Tuple[Optional[float], Optional[float]]
