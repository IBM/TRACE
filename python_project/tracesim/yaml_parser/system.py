# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""System YAML parser for hardware specification.

This module provides functionality to parse YAML-based hardware system specifications
and construct the corresponding C++ System objects. It handles:
- Loading and validating YAML configuration files
- Processing default values and inheritance (extends mechanism)
- Building hierarchical resource structures with topological sorting
- Creating C++ bindings for ResourceNodes, Ops, InterconnectEdges, and System

The main entry point is :func:`parse_system_yaml`, which reads a system YAML file
and returns a fully constructed System object ready for compilation.

Example:
    Basic system loading::

        from tracesim.yaml_parser.system import parse_system_yaml

        system = parse_system_yaml("yaml/system.yaml")
        system.verify()

    With compile options and overrides::

        from tracesim.torch_compile_backend.compile_options import CompileOptions

        options = CompileOptions(
            system_path="yaml/system.yaml",
            system_overrides={
                "ops": {
                    "tile_vmm": {"base_latency": 50}
                }
            }
        )
        system = parse_system_yaml(options.system_path, options)

See Also:
    - :class:`tracesim.trace_bindings.System`: C++ System class
    - :class:`tracesim.trace_bindings.ResourceNode`: Hierarchical resource nodes
    - :mod:`tracesim.yaml_parser.edge_parser`: Edge parsing utilities
"""

import yaml
import copy
from collections import deque
from .edge_parser import expand_edges, edges_to_svg
from tracesim.trace_bindings import (
    Op,
    Implementor,
    Coordinate2D,
    ResourceNode as ResourceNode,
    InterconnectEdge as InterconnectEdge,
    InterconnectEdgeType as InterconnectEdgeType,
    SchedulingDependencyType,
    System,
)
from tracesim.yaml_parser.utils import UniqueKeyLoader
from .utils import expand_coords, try_eval


def build_dict(dict_key: str, dictionary: dict) -> None:
    """Build and resolve inheritance for ops, interconnects, or nodes dictionaries.

    Processes a dictionary section from the system YAML to resolve default values
    and inheritance relationships. Handles two inheritance mechanisms:
    1. Default inheritance: All entries inherit from "default_<type>" if present
    2. Explicit inheritance: Entries with "extends" field inherit from named base

    The function modifies the dictionary in-place, expanding all inheritance
    relationships and validating that all required fields have values.

    Args:
        dict_key: Section name ("ops", "interconnects", "nodes", or "implementations").
        dictionary: Dictionary to process, modified in-place.

    Raises:
        TypeError: If any field remains None after inheritance resolution.

    Note:
        The "implementations" section is skipped as it doesn't use inheritance.
        The default entry (e.g., "default_op") is removed after processing.

    Example:
        YAML with default inheritance::
            use_default_ops: true # Load system_defaults.yaml
            ops:
              alu_add:
                type: add
                # Inherits width and base_latency from default_op defined in system_defaults.yaml
              alu_mul:
                type: mul
                base_latency: 20  # Overrides default
              simd_mul:
                extends: alu_mul # Inherits from alu_mul
                width: 1000
    """
    if dict_key == "implementations":
        return
    default_map = "default_" + dict_key[0:-1]
    # If there is a default object, initialize all non-extending objects
    # based on this object
    if default_map in dictionary:
        for name, properties in dictionary.items():
            properties = properties if properties else {}
            if name == default_map:
                continue
            if properties and "extends" in properties:
                continue
            base_op_properties = copy.copy(dictionary[default_map])
            for key, value in properties.items():
                base_op_properties[key] = value
            # Check if there are any uninitialized fields
            for key, value in base_op_properties.items():
                if value is None:
                    raise TypeError(f"Key {key} has no value in {dict_key}")
            dictionary[name] = base_op_properties

        del dictionary[default_map]
    # Now extend any other objects that extend off a base object
    for name, properties in dictionary.items():
        if "extends" in properties:
            base_op = properties["extends"]
            base_op_properties = copy.copy(dictionary[base_op])
            for key, value in properties.items():
                if key != "extends":
                    base_op_properties[key] = value
            dictionary[name] = base_op_properties


def print_map(m: dict, i: int = 0) -> None:
    """Print a nested dictionary structure to stdout with indentation.

    Recursively prints dictionary contents with hierarchical indentation for
    readability. Handles nested dictionaries and lists.

    Args:
        m: Dictionary to print.
        i: Current indentation level (number of spaces). Defaults to 0.

    Example:
        Printing a nested structure::

            config = {
                "ops": {
                    "alu_add": {"type": "add", "width": 32},
                    "tile_vmm": {"type": "vmm", "width": 512}
                }
            }
            print_map(config)
            # Output:
            # ops:
            #  alu_add:
            #   type: add
            #   width: 32
            #  tile_vmm:
            #   type: vmm
            #   width: 512
    """
    spacing = " " * i
    for k, v in m.items():
        print(spacing + k + ":", end=" ")
        if isinstance(v, dict):
            print("")
            print_map(v, i + 1)
        elif isinstance(v, list):
            for _v in v:
                if isinstance(_v, dict):
                    print("")
                    print_map(_v, i + 1)
                else:
                    print(_v)
        else:
            print(v)


def build_op(op_to_build: str, maps: dict, impl_map: dict) -> Op:
    """Build a C++ Op object from YAML properties.

    Creates an Op instance with the specified name, extracting properties from
    the ops dictionary and creating a corresponding Implementor entry. The Op
    is assigned a unique ID based on its position in the ops dictionary.

    Args:
        op_to_build: Name of the operation to build.
        maps: Complete system maps dictionary containing "ops" section.
        impl_map: Dictionary to populate with Implementor objects (modified in-place).

    Returns:
        Constructed Op object with all properties set.

    Raises:
        RuntimeError: If the specified op name is not found in maps["ops"].

    Note:
        This function modifies impl_map by adding an Implementor entry for the op.
        The op_id is determined by the op's position in the iteration order.

    Example:
        Building an op from parsed YAML::

            maps = {
                "ops": {
                    "alu_add": {
                        "type": "add",
                        "width": 32,
                        "base_latency": 5,
                        "tags": ["digital"],
                        "transformations": {}
                    }
                }
            }
            impl_map = {}
            op = build_op("alu_add", maps, impl_map)
    """

    op_id = 0
    for op_name, op_properties in maps["ops"].items():
        if op_name != op_to_build:
            op_id += 1
            continue
        op_properties = copy.copy(op_properties)
        op_properties["id"] = op_id
        impl_tags = set(op_properties.pop("tags"))
        sorted_transformations = []
        transformations = op_properties.pop("transformations")
        for key, value in transformations.items():
            sorted_transformations.append((key, value))
        impl_map[op_name] = Implementor(
            op_name,
            op_properties["type"],
            impl_tags,
            op_properties["width"],
            sorted_transformations,
        )
        return Op(**(op_properties | {"name": op_name}))
    raise RuntimeError(f"Did not find op {op_to_build}")


def build_system(maps: dict) -> System:
    """Build a complete System object from parsed YAML maps.

    Constructs the hierarchical hardware system by:
    1. Topologically sorting nodes by dependencies (leaf nodes first)
    2. Creating ResourceNode objects bottom-up with their ops and interconnects
    3. Cloning and placing sub-nodes at specified 2D coordinates
    4. Building InterconnectEdge objects between resources
    5. Constructing the final System with root node and implementation mappings

    Args:
        maps: Dictionary containing parsed YAML sections:
            - "nodes": Node definitions with vertices and edges
            - "interconnects": Interconnect specifications
            - "ops": Operation definitions
            - "implementations": High-level op to hardware mappings

    Returns:
        Fully constructed and verified System object.

    Raises:
        ValueError: If circular dependencies exist in node definitions or
            duplicate coordinates are found.
        IndexError: If an edge references a non-existent vertex coordinate.
        KeyError: If an interconnect edge references an undefined interconnect type.

    Note:
        The function performs topological sorting to ensure nodes are created
        in dependency order. The last node in the sorted order becomes the
        system root.

    Example:
        Building a system from parsed YAML::

            maps = {
                "nodes": {
                    "alu": {"ops": ["alu_add"], "vertices": {}, "edges": []},
                    "system": {"vertices": {"(0,0)": "alu"}, "edges": []}
                },
                "interconnects": {...},
                "ops": {...},
                "implementations": {...}
            }
            system = build_system(maps)
    """

    def topological_sort(adj_list: dict) -> list:
        """Perform topological sort on node dependency graph.

        Uses Kahn's algorithm to sort nodes such that dependencies come before
        dependents. Detects circular dependencies.

        Args:
            adj_list: Adjacency list mapping node names to their dependencies.

        Returns:
            List of node names in topological order.

        Raises:
            ValueError: If circular dependencies are detected.
        """
        in_degree = dict.fromkeys(adj_list, 0)
        for node in adj_list:
            for neighbor in adj_list[node]:
                in_degree[neighbor] += 1

        queue = deque([node for node in adj_list if in_degree[node] == 0])
        topo_order = []
        while queue:
            node = queue.popleft()
            topo_order.append(node)

            for neighbor in adj_list[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(topo_order) != len(adj_list):
            raise ValueError("Reciprocal dependencies in yaml.")
        return topo_order

    nodes = maps["nodes"]
    interconnects = maps["interconnects"]
    impl_map = {}

    dependency_list = {}
    for node in nodes:
        outdegrees = list(set(nodes[node]["vertices"].values()))
        dependency_list[node] = list(outdegrees)

    # topologies should be created without breaking the dependency chain
    ordered_nodes = topological_sort(dependency_list)[::-1]

    created_topologies = {}

    for node_name in ordered_nodes:
        node_properties = nodes[node_name]
        vertices = node_properties.get("vertices") or {}
        edges = node_properties.get("edges") or []
        node_latency_lambda = node_properties.get("latency_lambda") or "sum"
        channels = node_properties.get("channels")
        ops = node_properties.get("ops", [])
        ops = [build_op(op, maps, impl_map) for op in ops]

        vertex_map = []
        edge_list = []

        def check_duplicate(coord: Coordinate2D, vertex_map: list) -> None:
            """Check for duplicate coordinates in vertex map.

            Args:
                coord: Coordinate to check.
                vertex_map: List of (coordinate, node) tuples.

            Raises:
                ValueError: If coordinate already exists in vertex_map.
            """
            if next((v for v in vertex_map if v[0] == coord), None) is not None:
                raise ValueError(f"Duplicate coordinate {coord} found in vertices")

        # add vertex map
        for coordinate, vertex_name in vertices.items():
            coords = expand_coords(coordinate)
            for coord in coords:
                coordinate_object = Coordinate2D(*coord)
                check_duplicate(coordinate_object, vertex_map)
                node_object = created_topologies[vertex_name]
                vertex_map.append((coordinate_object, node_object.cloneResource()))

        def check_vertex(node_name: str, vert: tuple, vertex_map: list) -> None:
            """Verify that a vertex coordinate exists in the vertex map.

            Args:
                node_name: Name of the node being processed (for error messages).
                vert: Vertex coordinate tuple (x, y).
                vertex_map: List of (coordinate, node) tuples.

            Raises:
                IndexError: If vertex coordinate not found in vertex_map.
            """
            if not any(m[0].x() == vert[0] and m[0].y() == vert[1] for m in vertex_map):
                raise IndexError(f"Vertex {vert} not found in vertex_map in {node_name}")

        # add edge map
        expanded_edges = expand_edges(edges)
        for edge in expanded_edges:
            src_vert = edge.src.coordinates
            trg_vert = edge.trg.coordinates
            check_vertex(node_name, src_vert, vertex_map)
            check_vertex(node_name, trg_vert, vertex_map)
            edge_map = interconnects[edge.edge_type]
            try:
                edge_object = InterconnectEdge(
                    edge.src.subnode,
                    edge.trg.subnode,
                    edge.edge_type,
                    edge_map["type"],
                    InterconnectEdgeType.__entries[edge_map["dir"]][0],
                    edge_map["width"],
                    edge_map["base_latency"],
                    edge_map["pipeline_stages"],
                    edge_map["latency_lambda"],
                    edge_map["stage"],
                    try_eval(edge_map["dynamic_energy"]),
                    try_eval(edge_map["static_energy"]),
                    edge_map["gatable"],
                    SchedulingDependencyType.__entries[edge_map["following_edge_type"]][0],
                    edge_map["report_category"],
                    edge_map.get("channels", 1),
                )
            except KeyError as ke:
                raise Exception(
                    f"Error while building interconnect edge for {edge.edge_type}"
                ) from ke
            edge_list.append(((Coordinate2D(*src_vert), Coordinate2D(*trg_vert)), edge_object))
        if "plot_edges" in node_properties:
            edges_to_svg(expanded_edges, output_path=node_properties["plot_edges"])
        new_node = ResourceNode(
            node_name,
            vertex_map,
            edge_list,
            ops,
            channels,
            node_latency_lambda,
        )
        for op in ops:
            op.parent(new_node)
        created_topologies[node_name] = new_node

    system_node = created_topologies[ordered_nodes[-1]].cloneResource()
    system = System(system_node, impl_map, maps["implementations"])
    system.verify()
    return system


def _apply_overrides(maps: dict, overrides: dict) -> None:
    """Apply runtime overrides to system configuration maps.

    Modifies the parsed YAML maps by applying override values from CompileOptions.
    Overrides can add new entries or update existing ones in any valid section.

    Args:
        maps: System configuration maps to modify (modified in-place).
        overrides: Dictionary of overrides organized by section name.

    Raises:
        ValueError: If override references an unknown section name.

    Note:
        This function modifies maps in-place. Overrides are applied before
        inheritance resolution, so changes to base entries propagate to
        children via the extends mechanism.

    Example:
        Applying overrides::

            maps = {"ops": {"tile_vmm": {"base_latency": 100}}}
            overrides = {"ops": {"tile_vmm": {"base_latency": 50}}}
            _apply_overrides(maps, overrides)
            # maps["ops"]["tile_vmm"]["base_latency"] is now 50
    """
    valid_sections = set(maps.keys())
    for section, entries in overrides.items():
        if section not in valid_sections:
            raise ValueError(
                f"system_overrides: unknown section '{section}'. Valid sections: {valid_sections}"
            )
        for entry_name, fields in entries.items():
            if entry_name not in maps[section]:
                maps[section][entry_name] = {}
            if isinstance(fields, dict):
                maps[section][entry_name].update(fields)
            else:
                maps[section][entry_name] = fields


def parse_system_yaml(filename: str, compile_options=None) -> System:
    """Parse a system YAML file and construct a System object.

    Main entry point for loading hardware system specifications. Reads a YAML
    file defining the hardware architecture and constructs the corresponding
    C++ System object with all resources, operations, and interconnections.

    The parsing process:
    1. Load YAML file with unique key validation
    2. Merge default sections (prefixed with "default_")
    3. Apply runtime overrides from compile_options if provided
    4. Resolve inheritance relationships (defaults and extends)
    5. Build C++ System object with topological sorting
    6. Verify system configuration

    Args:
        filename: Path to the system YAML file.
        compile_options: Optional CompileOptions object containing system_overrides.

    Returns:
        Fully constructed and verified System object ready for compilation.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML file is malformed.
        TypeError: If required fields are missing after inheritance resolution.
        ValueError: If circular dependencies exist or invalid overrides are specified.

    Note:
        System overrides from compile_options are applied after loading YAML
        but before inheritance propagation, so overrides on base entries are
        inherited by children via the extends mechanism.

    Example:
        Basic usage::

            from tracesim.yaml_parser.system import parse_system_yaml

            system = parse_system_yaml("yaml/system.yaml")
            system.verify()

        With compile options::

            from tracesim.torch_compile_backend.compile_options import CompileOptions

            options = CompileOptions(
                system_path="yaml/system.yaml",
                system_overrides={
                    "ops": {
                        "tile_vmm": {"base_latency": 50}
                    }
                }
            )
            system = parse_system_yaml(options.system_path, options)

    See Also:
        - :class:`tracesim.trace_bindings.System`: The returned System class
        - :class:`tracesim.torch_compile_backend.compile_options.CompileOptions`: Compilation options
        - :mod:`tracesim.yaml_parser.edge_parser`: Edge parsing utilities
    """
    maps = {"nodes": {}, "interconnects": {}, "ops": {}, "implementations": {}}
    with open(filename, "r") as f:
        loaded_yaml = yaml.load(f, UniqueKeyLoader)
        if loaded_yaml is not None:
            for k, v in loaded_yaml.items():
                # If the key is from the default_system yaml, strip default_ and insert the
                # default object into the standard map
                if "default_" in k:
                    k = k.split("default_")[1]
                maps[k] = {**maps[k], **v}
    if compile_options is not None and compile_options.system_overrides:
        _apply_overrides(maps, compile_options.system_overrides)
    for key, section in maps.items():
        build_dict(key, section)

    return build_system(maps)
