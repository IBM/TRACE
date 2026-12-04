# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for the performance explorer.

This module keeps argument parsing and orchestration separate from plotting and
energy calculations.

All inputs are passed as option flags (there are no positional arguments):

- ``--data_yaml``: performance data YAML file (default: ``performance.yaml``).
- ``--config_yaml``: optional plot options YAML file (ordering, renaming and
  exclusion of the plotted elements); no rules are applied if omitted.
- ``--output``: optional output folder. If given, the timeline, summed energy and
  gated static energy SVG plots and the energy CSV are written there as
  ``<data_yaml stem>_elements.svg``, ``<stem>_summed_energy.svg``,
  ``<stem>_gated_static.svg`` and ``<stem>_energy.csv``. The folder is created if
  needed. If omitted, no files are written.

In both cases the interactive energy explorer GUI is opened afterwards.

Example:
    Generating outputs from a performance YAML file, run from the
    ``performance_explorer`` directory::

        python performance_explorer.py --data_yaml known_good_performance.yaml --output /tmp/perfexp

    Add ``--config_yaml <plot_options.yaml>`` to apply plot options.
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import apply_order_and_rename, load_plot_options
from .gui import show_summed_energy_gui
from .loader import iter_active_elements, load_run_vals
from .static_outputs import plot_gated_energy, plot_summed_energy, save_energy_csv
from .style import configure_matplotlib
from .timeline import plot_elements
from .energy_profiles import build_energy_profiles


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for performance exploration.

    Args:
        argv: Optional argument sequence. If None, arguments are read from
            `sys.argv`.

    Returns:
        Parsed argparse namespace with data, config, and output paths.
    """

    parser = argparse.ArgumentParser(
        description="Generate performance timelines plus static/dynamic energy SVG plots."
    )
    parser.add_argument(
        "--data_yaml",
        nargs="?",
        default="performance.yaml",
        help="Path to the performance data YAML file (default: performance.yaml).",
    )
    parser.add_argument(
        "--config_yaml",
        nargs="?",
        help="Path to the plot options YAML file (default: empty).",
    )
    parser.add_argument(
        "--output",
        nargs="?",
        type=Path,
        help="Optional output folder path for all SVG plots (default empty).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Load data, generate outputs, and launch the interactive GUI.

    Args:
        argv: Optional command-line argument sequence for tests or callers.

    Raises:
        FileNotFoundError: If the data YAML or provided config YAML is missing.
    """

    configure_matplotlib()
    args = parse_args(argv)
    data_path = Path(args.data_yaml)
    config_path = args.config_yaml
    order_by, rename, exclude = load_plot_options(str(config_path) if config_path else None)
    run_vals = load_run_vals(str(data_path))
    elements = apply_order_and_rename(
        list(iter_active_elements(run_vals)),
        order_by,
        rename,
        exclude,
    )
    if not elements:
        print("No active cycles found to plot.")
        return

    base_name = data_path.stem or data_path.name
    profiles = build_energy_profiles(run_vals)
    if args.output:
        elements_path = args.output / f"{base_name}_elements.svg"
        energy_path = args.output / f"{base_name}_summed_energy.svg"
        gated_path = args.output / f"{base_name}_gated_static.svg"
        csv_path = args.output / f"{base_name}_energy.csv"
        plot_elements(elements, elements_path)
        plot_summed_energy(profiles, energy_path)
        plot_gated_energy(profiles, gated_path)
        save_energy_csv(profiles, csv_path)
    show_summed_energy_gui(run_vals, profiles, elements)
