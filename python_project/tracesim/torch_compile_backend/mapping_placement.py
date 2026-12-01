# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Job mapping and placement utilities for TRACE compilation.

This module provides functions for mapping virtual operations to hardware
flavors and placing jobs on specific hardware nodes, with interactive mode
for manual adjustment.

The main components are:
    - map_jobs: Map virtual operations to hardware op flavors
    - place_jobs: Place jobs on specific hardware nodes
    - optimize_transfer_jobs: Optimize data transfer routing

These functions are typically called from transformation pipeline YAML files
and handle file generation, caching, and interactive editing workflows.

See Also:
    - :class:`CompileOptions`: Configuration options for mapping and placement
    - :func:`should_recompute`: Utility for determining when to regenerate files
    - :mod:`tracesim.trace_bindings`: C++ bindings for transformations
"""

from .utils import should_recompute
import yaml
import tracesim.trace_bindings as traceb


def map_jobs(layer_job_graph, options) -> dict:
    """Map virtual operations to hardware op types.

    Generates or loads a mapping from virtual operation nodes to specific
    hardware operation types (e.g., mapping a dense_layer to tile_vmm).
    Supports interactive mode for manual mapping adjustment.

    Args:
        layer_job_graph: LayerJobGraph containing virtual nodes to map.
        options: CompileOptions with mapping configuration including:
            - mapping_path: Path to save/load mapping YAML
            - reuse_mapping: Whether to reuse existing mapping
            - mapping_preference: Preference for analog/digital hardware
            - interactive: List of interactive stages

    Returns:
        Dictionary mapping layer names to mapped operation names.
        Example: {"layer_0": "tile_vmm", "layer_1": "alu_add"}

    Note:
        The function generates a mapping.yaml file with the following structure::

            0:
              mapped_op: "tile_vmm"
              name: "trace_ops::dense_layer"
            1:
              mapped_op: "alu_add"
              name: "aten::add"

        If "mapping" is in options.interactive, execution pauses to allow
        manual editing of the mapping file before continuing.

    Example:
        Automatic mapping::

            options = CompileOptions(
                mapping_path="yaml/mapping.yaml",
                mapping_preference=MappingPreference.ANALOG
            )
            mapping_d = map_jobs(layer_job_graph, options)

        Interactive mapping::

            options = CompileOptions(
                mapping_path="yaml/mapping.yaml",
                interactive=["mapping"]
            )
            mapping_d = map_jobs(layer_job_graph, options)
            # Execution pauses for manual editing

    See Also:
        - :class:`CompileOptions`: Configuration options
        - :class:`MappingPreference`: Hardware preference enumeration
        - :func:`should_recompute`: Determines when to regenerate mapping
    """
    if should_recompute(options.mapping_path, options.reuse_mapping, options.interactive):
        layer_job_graph.map_jobs(options.mapping_path, options.mapping_preference)
        if "mapping" in options.interactive:
            input(f"Update {options.mapping_path} and press Enter to continue...")

    with open(options.mapping_path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return {key: value["mapped_op"] for key, value in d.items()}


def place_jobs(layer_job_graph, options) -> None:
    """Place jobs on specific hardware nodes.

    Generates or loads a placement mapping that assigns each job to a specific
    hardware node in the system. Supports interactive mode for manual placement
    adjustment.

    Args:
        layer_job_graph: LayerJobGraph with jobs to place.
        options: CompileOptions with placement configuration including:
            - placement_path: Path to save/load placement YAML
            - reuse_placement: Whether to reuse existing placement
            - render_pdfs: Whether to generate PDF visualizations
            - interactive: List of interactive stages

    Note:
        The function generates a placement.yaml file with the following structure::

            0:
              mapped_op: trace_ops::dense_layer
              mapping: tile_vmm
              resource: 28.36.37.24.7
            1:
              mapped_op: trace_ops::dense_layer
              mapping: tile_vmm
              resource: 28.36.38.26.7

        If "placement" is in options.interactive, execution pauses to allow
        manual editing of the placement file before continuing.

        The function also generates a debug graph visualization at
        "debug/auto_jobs_placed" showing the automatic placement.

    Example:
        Automatic placement::

            options = CompileOptions(
                placement_path="yaml/placement.yaml",
                reuse_placement=False
            )
            place_jobs(layer_job_graph, options)

        Interactive placement::

            options = CompileOptions(
                placement_path="yaml/placement.yaml",
                interactive=["placement"]
            )
            place_jobs(layer_job_graph, options)
            # Execution pauses for manual editing

    See Also:
        - :class:`CompileOptions`: Configuration options
        - :func:`map_jobs`: Maps operations before placement
        - :func:`should_recompute`: Determines when to regenerate placement
    """
    if should_recompute(options.placement_path, options.reuse_placement, options.interactive):
        layer_job_graph.place_jobs(options.placement_path)
        layer_job_graph.write_graph("debug/auto_jobs_placed", render_pdf=options.render_pdfs)
        if "placement" in options.interactive:
            input(f"Update {options.placement_path} and press Enter to continue...")

    layer_job_graph.set_placement(options.placement_path)


def optimize_transfer_jobs(layer_job_graph, system, options) -> None:
    """Optimize data transfer routing between hardware nodes.

    Applies routing optimization to transfer jobs, finding efficient paths
    through the interconnect fabric. Supports interactive mode for manual
    routing adjustment.

    Args:
        layer_job_graph: LayerJobGraph with transfer jobs to optimize.
        system: Hardware system specification with interconnect topology.
        options: CompileOptions with routing configuration including:
            - routing_path: Path to save/load routing YAML
            - reuse_routing: Whether to reuse existing routing
            - interactive: List of interactive stages

    Note:
        The optimization uses the "min_hop" method to minimize the number
        of hops through the interconnect fabric. The routing is saved to
        a YAML file for reuse.

        If "routing" is in options.interactive, execution pauses to allow
        manual editing of the routing file before continuing.

        This transformation is not used right now.

    Example:
        Automatic routing optimization::

            options = CompileOptions(
                routing_path="yaml/routing.yaml",
                reuse_routing=False
            )
            optimize_transfer_jobs(layer_job_graph, system, options)

        Interactive routing::

            options = CompileOptions(
                routing_path="yaml/routing.yaml",
                interactive=["routing"]
            )
            optimize_transfer_jobs(layer_job_graph, system, options)
            # Execution pauses for manual editing

    See Also:
        - :func:`place_jobs`: Places jobs before transfer optimization
        - :class:`CompileOptions`: Configuration options
    """
    if should_recompute(options.routing_path, options.reuse_routing, options.interactive):
        traceb.apply_isomorphism(
            layer_job_graph,
            "optimize_transfer_jobs",
            method="min_hop",
            yaml_path=options.routing_path,
            system=system,
        )
        if "routing" in options.interactive:
            input(f"Update {options.routing_path} and press Enter to continue...")
    else:
        layer_job_graph.set_routing(options.routing_path)
