# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for TRACE torch compile backend.

This module provides utility functions for graph visualization, interactive
prompts, and file management during the TRACE compilation process. These
utilities support debugging, user interaction, and decision-making workflows.

The main components are:
    - plot_fx_graph: Visualize PyTorch FX graphs as SVG/PDF
    - remove_floating_nodes: Clean up unused nodes from FX graphs
    - query_yes_no: Interactive yes/no prompts
    - query_scheduler: Interactive scheduler selection
    - should_recompute: Determine when to regenerate cached files
    - warn_once: Emit warnings only once per message

See Also:
    - :class:`CompileOptions`: Configuration options using these utilities
    - :func:`torch_fx_to_layer_job_graph.TorchFxToGHL`: Uses graph utilities
"""

from __future__ import annotations
import torch
import sys
import cairosvg
import tracesim.logging.logging as logging
import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed import FileDescriptorOrPath

#: Global list tracking warning messages that have been emitted.
#: Used by warn_once to prevent duplicate warnings.
warned_messages = []


def warn_once(msg: str) -> None:
    """Emit a warning message only once per unique message.

    Tracks warning messages globally and only logs each unique message
    the first time it is encountered. Subsequent calls with the same
    message are silently ignored.

    Args:
        msg: Warning message to emit.

    Note:
        The warning tracking persists for the lifetime of the Python process.
        Messages are compared by exact string equality.
    """
    if msg in warned_messages:
        return
    warned_messages.append(msg)
    logging.warn(msg)


def plot_fx_graph(graph: torch.fx.GraphModule, file_path: str, label: str = "") -> None:
    """Visualize a PyTorch FX graph as SVG or PDF.

    Generates a visual representation of an FX graph using Graphviz,
    saving it as SVG and optionally converting to PDF. Node labels
    containing single quotes are cleared for cleaner visualization.

    Args:
        graph: PyTorch FX GraphModule to visualize.
        file_path: Output file path. Must end with .svg or .pdf.
        label: Optional label for the graph visualization. Defaults to "".

    Raises:
        AssertionError: If file_path doesn't end with .svg or .pdf.

    Note:
        Always generates an SVG file. If file_path ends with .pdf, also
        generates a PDF by converting the SVG using cairosvg.

    See Also:
        - :class:`torch.fx.passes.graph_drawer.FxGraphDrawer`: Underlying visualization
    """
    assert len(file_path) > 4 and (
        file_path[-4:] == ".svg" or file_path[-4:] == ".pdf"
    ), "Format must be svg or pdf"
    g = torch.fx.passes.graph_drawer.FxGraphDrawer(graph, label)
    g_dot = g.get_dot_graph()
    for node in g_dot.get_nodes():
        if "'" in node.get_label():
            node.set_label("")

    with open(file_path[:-4] + ".svg", "wb") as f:
        f.write(g_dot.create_svg())

    if file_path[-4:] == ".pdf":
        cairosvg.svg2pdf(url=file_path[:-4] + ".svg", write_to=file_path)


def remove_floating_nodes(graph: torch.fx.Graph, fake_tensor_inputs: list) -> None:
    """Remove unused nodes from an FX graph and corresponding inputs.

    Identifies and removes nodes that have no users and no input dependencies,
    cleaning up the graph after transformations. Also removes corresponding
    entries from the fake_tensor_inputs list for nodes matching the pattern
    "argXX_YY".

    Args:
        graph: PyTorch FX Graph to clean up (modified in-place).
        fake_tensor_inputs: List of fake tensor inputs (modified in-place).

    Raises:
        ValueError: If a node name matches "arg" pattern but has invalid format.

    Note:
        This function modifies both the graph and fake_tensor_inputs in-place.
        Nodes are considered floating if they have:
        - No users (len(node.users) == 0)
        - No FX Node arguments

        Input arguments matching pattern "argXX_YY" are removed from
        fake_tensor_inputs at index XX.

    See Also:
        - :class:`torch.fx.Graph`: FX graph structure
    """
    to_delete = []
    for node in graph.nodes:
        if (
            len(node.users) == 0
            and len(
                torch.fx.node.map_arg(
                    node.args, lambda n: n if isinstance(n, torch.fx.Node) else None
                )
            )
            == 0
        ):
            to_delete.append(node)
    args_to_del = []
    for node in to_delete:
        if "arg" in node.name:
            m = re.fullmatch(r"arg(?P<xx>\d+)_(?P<yy>\d+)", node.name)
            if not m:
                raise ValueError("Bad format: expected 'argxx_yy'")
            xx = int(m.group(1))
            args_to_del.append(xx)
        graph.erase_node(node)
    args_to_del.sort(reverse=True)
    for arg_to_del in args_to_del:
        del fake_tensor_inputs[arg_to_del]


def query_yes_no(question: str, default: str = "yes") -> bool:
    """Prompt user for yes/no input with a default answer.

    Displays an interactive prompt and waits for user input, accepting
    various forms of yes/no responses. Returns a boolean result.

    Args:
        question: Question to display to the user.
        default: Default answer if user presses Enter without input.
            Must be "yes", "no", or None. Defaults to "yes".

    Returns:
        True if user answered yes, False if user answered no.

    Raises:
        ValueError: If default is not "yes", "no", or None.

    Note:
        Accepted yes responses: "yes", "y"
        Accepted no responses: "no", "n"
        Responses are case-insensitive.
        Loops until valid input is received.

    See Also:
        - :func:`should_recompute`: Uses this for file override prompts
    """
    valid = {"yes": True, "y": True, "no": False, "n": False}
    if default is None:
        prompt = " [y/n] "
    elif default == "yes":
        prompt = " [Y/n] "
    elif default == "no":
        prompt = " [y/N] "
    else:
        raise ValueError("invalid default answer: '%s'" % default)

    while True:
        sys.stdout.write(question + prompt)
        choice = input().lower()
        if default is not None and choice == "":
            return valid[default]
        elif choice in valid:
            return valid[choice]
        else:
            sys.stdout.write("Please respond with 'yes' or 'no' " "(or 'y' or 'n').\n")


def should_recompute(
    path: FileDescriptorOrPath, reuse_existing: bool | None, interactive: bool
) -> bool:
    """Determine whether to regenerate a cached file.

    Decides whether to recompute/regenerate a file based on its existence,
    user preference, and interactive mode. Used for mapping, placement, and
    routing file management.

    Args:
        path: Path to the file to check.
        reuse_existing: Explicit preference for reusing existing file.
            - True: Always reuse if file exists
            - False: Always regenerate
            - None: Prompt user if interactive, otherwise regenerate
        interactive: Whether to prompt user for decision when reuse_existing is None.

    Returns:
        True if the file should be regenerated, False if existing file should be reused.

    Note:
        Decision logic:
        1. If file doesn't exist: always return True (must regenerate)
        2. If reuse_existing is not None: return not reuse_existing
        3. If interactive: prompt user with query_yes_no
        4. If not interactive: return True (regenerate by default)

    See Also:
        - :func:`query_yes_no`: Interactive prompt used when reuse_existing is None
        - :func:`map_jobs`: Uses this for mapping file decisions
        - :func:`place_jobs`: Uses this for placement file decisions
    """
    if not os.path.exists(path):
        return True
    elif reuse_existing is not None:
        return not reuse_existing
    else:
        return not interactive or query_yes_no(f"{path} already exists. Override", default="yes")


def query_scheduler(question: str, default: int = 1, interactive: bool = True) -> str:
    """Prompt user to select a scheduler algorithm interactively.

    Displays a menu of available schedulers and prompts the user to select
    one. If not interactive, returns the default scheduler without prompting.

    Args:
        question: Question/prompt to display to the user.
        default: Default scheduler option (1-3). Defaults to 1 (BareBonesScheduler).
        interactive: Whether to prompt user for selection. If False, returns
            default scheduler immediately. Defaults to True.

    Returns:
        Name of the selected scheduler as a string:
            - "BareBonesScheduler" (option 1)
            - "ConflictAwareScheduler" (option 2)
            - "AntiDependencyScheduler" (option 3)

    Raises:
        ValueError: If default is not a valid option (1-3).

    Note:
        User can press Enter to accept default or type option number (1-3).
        Loops until valid input is received.

    See Also:
        - :class:`CallableLayerJobGraph`: Uses this for scheduler selection
        - :mod:`tracesim.trace_bindings`: Contains scheduler implementations
    """
    schedulers = {
        1: "BareBonesScheduler",
        2: "ConflictAwareScheduler",
        3: "AntiDependencyScheduler",
    }

    if default not in schedulers:
        raise ValueError(f"Invalid default option: {default}")

    if not interactive:
        return schedulers[default]

    prompt = f" [{default}] "
    for key, value in schedulers.items():
        prompt += f"\n{key}: {value}"

    while True:
        sys.stdout.write(f"{question}{prompt}\nSelect an option: ")
        choice = input().strip()

        if choice == "" and default in schedulers:
            return schedulers[default]
        elif choice.isdigit() and int(choice) in schedulers:
            return schedulers[int(choice)]
        else:
            sys.stdout.write("Please respond with a valid option (1-3).\n")
