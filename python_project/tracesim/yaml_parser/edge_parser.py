# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Utilities for parsing and expanding a DSL that describes edges between nodes
in a plane (or higher-dimensional grids) and exporting 2D graphs to SVG.

The canonical textual form looks like::

    ((selector[,group]),subnode)<edge_type[::mode]>((selector[,group]),subnode)

Where
  * `selector` may be:
        - a single integer (e.g. `3`),
        - an exclusive range `start..end` (e.g. `1..5` produces `1, 2, 3, 4`), or
        - a labelled axis selector such as `x=0..3` or `y=1`.
    Multiple selectors can be separated by commas to form Cartesian products,
    for example `((x=0..3,y=0..3),0)`.
  * `group` is an optional positive integer specified explicitly via
    `group=<int>` (or `g=<int>`) that defines how many consecutive selector
    results are bundled together for `zip` connectivity.
  * `subnode` chooses the internal subnode to connect within the coordinate.
  * `edge_type` is an arbitrary label.
  * `mode` defines how ranges on the source and target should be paired:
        - `zip` (default): pair coordinate groups in order; if one side contains
          a single group it is broadcast against all groups on the other side.
        - `all`: generate the Cartesian product of the source and target groups.

The module exposes `parse_edge_spec` to produce a structured representation,
`expand_edge_spec` to enumerate the actual edges represented by the DSL, and
`edges_to_svg` to render 2D edge collections.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from enum import Enum
from itertools import product
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

EDGE_PATTERN = re.compile(
    r"""
    ^\s*
    \(
        (?P<src_coord>\([^()]*\))
        \s*,\s*
        (?P<src_subnode>\d+)
    \)
    \s*<\s*
        (?P<edge_type>[^<>]+?)
    \s*>\s*
    \(
        (?P<trg_coord>\([^()]*\))
        \s*,\s*
        (?P<trg_subnode>\d+)
    \)
    \s*$
    """,
    re.VERBOSE,
)


class ConnectivityMode(str, Enum):
    """Defines how source and target ranges are connected."""

    ZIP = "zip"
    ALL = "all"

    @classmethod
    def from_string(cls, raw: str) -> "ConnectivityMode":
        raw = raw.strip().lower()
        if raw == "" or raw == cls.ZIP.value:
            return cls.ZIP
        if raw == cls.ALL.value:
            return cls.ALL
        raise ValueError(f"Unsupported connectivity mode: {raw}")


@dataclass(frozen=True)
class NodeRef:
    """Concrete node reference after expansion."""

    coordinates: Tuple[int, ...]
    subnode: int

    def __post_init__(self) -> None:
        if not isinstance(self.coordinates, tuple):
            object.__setattr__(self, "coordinates", (self.coordinates,))

    def as_tuple(self) -> Tuple[int, ...]:
        """Return the coordinate tuple."""
        return self.coordinates


@dataclass(frozen=True)
class CoordinateSpan:
    """Represents the selector part of an endpoint."""

    axis_names: Tuple[str, ...]
    axis_values: Tuple[Tuple[int, ...], ...]
    group_size: int = 1

    def coordinates(self) -> List[Tuple[int, ...]]:
        """Return the expanded coordinate tuples for this span."""
        if not self.axis_values:
            return []
        if len(self.axis_values) == 1:
            return [(value,) for value in self.axis_values[0]]
        return [tuple(coord) for coord in product(*self.axis_values)]

    def groups(self) -> List[Tuple[Tuple[int, ...], ...]]:
        """Split coordinates into contiguous groups."""
        coords = self.coordinates()
        chunk = self.group_size
        if chunk <= 0:
            raise ValueError("Group size must be a positive integer.")
        grouped: List[Tuple[Tuple[int, ...], ...]] = [
            tuple(coords[idx : idx + chunk]) for idx in range(0, len(coords), chunk)
        ]
        if grouped and len(grouped[-1]) != chunk:
            raise ValueError(
                "Coordinate span cannot be evenly divided into groups of size "
                f"{chunk}. Provide a compatible selector."
            )
        return grouped


@dataclass(frozen=True)
class EndpointSpec:
    """Endpoint definition combining coordinate span and subnode."""

    span: CoordinateSpan
    subnode: int

    def materialize(self, coordinate: Tuple[int, ...]) -> NodeRef:
        if not isinstance(coordinate, tuple):
            coordinate = (coordinate,)
        return NodeRef(coordinates=coordinate, subnode=self.subnode)


@dataclass(frozen=True)
class EdgePattern:
    """Structured representation of the DSL."""

    src: EndpointSpec
    trg: EndpointSpec
    edge_type: str
    connectivity: ConnectivityMode

    def expand(self) -> List["EdgeInstance"]:
        src_groups = self.src.span.groups()
        trg_groups = self.trg.span.groups()

        if not src_groups or not trg_groups:
            return []

        if self.connectivity is ConnectivityMode.ALL:
            pairings: List[Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]] = [
                (sg, tg) for sg in src_groups for tg in trg_groups
            ]
        else:
            pairings = _zip_groups(src_groups, trg_groups)

        edges: List[EdgeInstance] = []
        for src_group, trg_group in pairings:
            for src_coord in src_group:
                for trg_coord in trg_group:
                    edges.append(
                        EdgeInstance(
                            src=self.src.materialize(src_coord),
                            trg=self.trg.materialize(trg_coord),
                            edge_type=self.edge_type,
                        )
                    )
        return edges


@dataclass(frozen=True)
class EdgeInstance:
    """Concrete edge between two node references."""

    src: NodeRef
    trg: NodeRef
    edge_type: str


def parse_edge_spec(raw: str) -> EdgePattern:
    """Parse an edge specification string into an `EdgePattern`."""
    match = EDGE_PATTERN.match(raw)
    if not match:
        raise ValueError(f"Invalid edge specification: {raw}")

    src_coord = _parse_coordinate(match.group("src_coord"))
    trg_coord = _parse_coordinate(match.group("trg_coord"))

    edge_type_raw = match.group("edge_type").strip()
    edge_type, connectivity = _parse_edge_type(edge_type_raw)

    src_subnode = int(match.group("src_subnode"))
    trg_subnode = int(match.group("trg_subnode"))

    src = EndpointSpec(src_coord, src_subnode)
    trg = EndpointSpec(trg_coord, trg_subnode)

    return EdgePattern(src=src, trg=trg, edge_type=edge_type, connectivity=connectivity)


def expand_edge_spec(raw: str) -> List[EdgeInstance]:
    """Convenience wrapper returning the expanded edge instances."""
    return parse_edge_spec(raw).expand()


def expand_edges(raw_specs: Iterable[str]) -> List[EdgeInstance]:
    """Expand multiple edge specifications."""
    edges: List[EdgeInstance] = []
    for spec in raw_specs:
        edges.extend(expand_edge_spec(spec))
    return edges


def edges_to_svg(
    edges: Sequence[EdgeInstance],
    *,
    node_radius: float = 5.0,
    padding: float = 20.0,
    output_path: Optional[Union[str, Path]] = None,
    grid_scale: float = 40.0,
) -> str:
    """
    Render a set of edges to an SVG string when they describe a 2D graph.

    Parameters
    ----------
    edges:
        The edges to render. All coordinates must be 1D or 2D.
    node_radius:
        Radius in pixels used to draw nodes.
    padding:
        Extra margin around the bounding box.
    output_path:
        Optional filesystem path. When provided and the graph is renderable,
        the SVG is written to this location.
    grid_scale:
        Pixel multiplier applied to each unit change in coordinate space.

    Returns
    -------
    svg:
        SVG markup representing the graph. Empty string when the graph is not
        representable in 2D.
    """

    if not edges:
        svg = _empty_svg(node_radius, padding)
        _write_svg(svg, output_path)
        return svg

    all_nodes = {edge.src for edge in edges} | {edge.trg for edge in edges}
    max_dims = max(len(node.coordinates) for node in all_nodes)

    if max_dims > 2:
        warnings.warn(
            "Graph contains coordinates with more than two axes; SVG rendering is skipped.",
            stacklevel=2,
        )
        return ""

    coordinates = {node: _coerce_2d(node.coordinates) for node in all_nodes}

    scaled_coords = {
        node: (coord[0] * grid_scale, coord[1] * grid_scale) for node, coord in coordinates.items()
    }

    xs = [coord[0] for coord in scaled_coords.values()]
    ys = [coord[1] for coord in scaled_coords.values()]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = (max_x - min_x) + padding * 2 or padding * 2 + grid_scale
    height = (max_y - min_y) + padding * 2 or padding * 2 + grid_scale

    def to_canvas(point: Tuple[float, float]) -> Tuple[float, float]:
        x, y = point
        return (
            (x - min_x) + padding,
            height - ((y - min_y) + padding),
        )

    node_positions = {node: to_canvas(coord) for node, coord in scaled_coords.items()}

    svg_parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'xmlns="http://www.w3.org/2000/svg">',
        '<g stroke="black" stroke-width="1.5" fill="none">',
    ]

    for edge in edges:
        src_pos = node_positions[edge.src]
        trg_pos = node_positions[edge.trg]
        svg_parts.append(
            f'<line x1="{src_pos[0]}" y1="{src_pos[1]}" x2="{trg_pos[0]}" y2="{trg_pos[1]}" '
            f'stroke="#555" />'
        )
    svg_parts.append("</g>")

    svg_parts.append('<g fill="#1f77b4" stroke="white" stroke-width="1">')
    for node, (x, y) in node_positions.items():
        svg_parts.append(f'<circle cx="{x}" cy="{y}" r="{node_radius}" />')
        label = ",".join(str(value) for value in node.coordinates)
        svg_parts.append(
            f'<text x="{x}" y="{y - node_radius - 2}" '
            'font-size="10" text-anchor="middle" fill="#333">'
            f"{label}</text>"
        )
    svg_parts.append("</g>")
    svg_parts.append("</svg>")

    svg = "\n".join(svg_parts)
    _write_svg(svg, output_path)
    return svg


def _empty_svg(node_radius: float, padding: float) -> str:
    size = node_radius * 2 + padding * 2
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        'xmlns="http://www.w3.org/2000/svg">\n'
        "</svg>"
    )


def _coerce_2d(coords: Tuple[int, ...]) -> Tuple[float, float]:
    if len(coords) == 1:
        return float(coords[0]), 0.0
    if len(coords) == 2:
        return float(coords[0]), float(coords[1])
    raise ValueError("Coordinates with more than two axes cannot be coerced to 2D.")


def _write_svg(svg: str, output_path: Optional[Union[str, Path]]) -> None:
    if not output_path or svg == "":
        return
    path = Path(output_path)
    path.write_text(svg, encoding="utf-8")


def _parse_coordinate(raw: str) -> CoordinateSpan:
    body = raw.strip()[1:-1]  # strip outer parentheses
    tokens = [part.strip() for part in body.split(",") if part.strip()]
    if not tokens:
        raise ValueError("Coordinate must include at least one selector.")

    axis_names: List[str] = []
    axis_values: List[Tuple[int, ...]] = []
    group_size = 1

    for token in tokens:
        if "=" in token:
            key, value = token.split("=", maxsplit=1)
            key = key.strip().lower()
            value = value.strip()
            if key in {"group", "g"}:
                group_size = int(value)
                if group_size <= 0:
                    raise ValueError("Group size must be a positive integer.")
            else:
                axis_names.append(key)
                axis_values.append(tuple(_parse_selector(value)))
        else:
            axis_names.append(f"axis{len(axis_names)}")
            axis_values.append(tuple(_parse_selector(token)))

    if not axis_values or any(len(values) == 0 for values in axis_values):
        raise ValueError("Selector produced no coordinates.")

    span = CoordinateSpan(
        axis_names=tuple(axis_names),
        axis_values=tuple(axis_values),
        group_size=group_size,
    )

    coordinates = span.coordinates()
    if group_size > len(coordinates):
        raise ValueError(
            f"Group size {group_size} is larger than the number of coordinates {len(coordinates)}."
        )

    return span


def _parse_selector(raw: str) -> Sequence[int]:
    if ".." in raw:
        start_str, end_str = raw.split("..", maxsplit=1)
        start = int(start_str.strip())
        end = int(end_str.strip())
        if start >= end:
            raise ValueError("Range selector requires start < end for exclusive ranges.")
        return list(range(start, end))
    return [int(raw)]


def _parse_edge_type(raw: str) -> Tuple[str, ConnectivityMode]:
    if "::" in raw:
        edge_type, mode = raw.split("::", maxsplit=1)
        if not edge_type.strip():
            raise ValueError("Edge type must be non-empty.")
        return edge_type.strip(), ConnectivityMode.from_string(mode)
    return raw, ConnectivityMode.ZIP


def _zip_groups(
    src_groups: Sequence[Tuple[Tuple[int, ...], ...]],
    trg_groups: Sequence[Tuple[Tuple[int, ...], ...]],
) -> List[Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]]:
    if len(src_groups) == len(trg_groups):
        return list(zip(src_groups, trg_groups, strict=False))
    if len(src_groups) == 1 and len(trg_groups) >= 1:
        return [(src_groups[0], trg_group) for trg_group in trg_groups]
    if len(trg_groups) == 1 and len(src_groups) >= 1:
        return [(src_group, trg_groups[0]) for src_group in src_groups]
    raise ValueError(
        "Cannot align source and target groups with zip connectivity. "
        f"Source groups: {len(src_groups)}, target groups: {len(trg_groups)}."
    )


__all__ = [
    "ConnectivityMode",
    "CoordinateSpan",
    "EdgeInstance",
    "EdgePattern",
    "EndpointSpec",
    "NodeRef",
    "edges_to_svg",
    "expand_edge_spec",
    "expand_edges",
    "parse_edge_spec",
]
