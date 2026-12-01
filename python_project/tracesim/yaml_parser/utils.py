# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""YAML parsing utilities for system configuration.

This module provides utility functions and classes for parsing YAML-based system
configuration files. It includes:
- Coordinate expansion for 2D resource layouts
- Custom YAML loader with duplicate key detection and import support
- Expression evaluation utilities

The main components are:
- :class:`UniqueKeyLoader`: Custom YAML loader with import and validation features
- :func:`expand_coords`: Expands coordinate range specifications
- :func:`try_eval`: Safe evaluation of string expressions

See Also:
    - :mod:`tracesim.yaml_parser.system`: System YAML parser
    - :mod:`tracesim.yaml_parser.edge_parser`: Edge parsing utilities
"""

import yaml
import os
import re
from typing import List, Tuple
from pathlib import Path


def import_file(file_name: str, temp_node_value: list) -> None:
    """Import a YAML file and merge its contents into the current node.

    Loads a YAML file using UniqueKeyLoader and extends the current node's
    value list with the imported key-value pairs as YAML scalar nodes.

    Args:
        file_name: Path to the YAML file to import.
        temp_node_value: List of YAML node tuples to extend with imported data.
            Modified in-place.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.

    Note:
        This function is used internally by UniqueKeyLoader to handle "import"
        directives in YAML files. The imported data is merged at the YAML node
        level before final construction.

    Example:
        Internal usage in UniqueKeyLoader::

            # In YAML file:
            # import: "defaults.yaml"
            # custom_field: value

            # The import_file function merges defaults.yaml contents
            # before the custom_field is processed
    """
    with open(file_name, "r") as f:
        imported_data = yaml.load(f, UniqueKeyLoader)
    # Merge imported data into current node
    temp_node_value.extend(
        [
            (
                yaml.ScalarNode(tag="tag:yaml.org,2002:str", value=k),
                yaml.ScalarNode(tag="tag:yaml.org,2002:str", value=v),
            )
            for k, v in imported_data.items()
        ]
    )


def expand_coords(spec: str) -> List[Tuple[int, int]]:
    """Expand a coordinate range specification into a list of (x, y) tuples.

    Parses coordinate specifications that can include single points or ranges,
    expanding them into all individual coordinate pairs.

    Args:
        spec: Coordinate specification string in format "(x,y)" or "(x1..x2,y1..y2)".
            Whitespace is ignored. Ranges use ".." separator and are inclusive.

    Returns:
        List of (x, y) integer coordinate tuples in the expanded range.

    Raises:
        ValueError: If the specification format is invalid (missing parentheses,
            wrong number of parts, or invalid axis specification).

    Note:
        Ranges are inclusive on both ends. If start > end in a range, the
        expansion proceeds in descending order.

    Example:
        Single coordinate::

            expand_coords('(0,0)')
            # Returns: [(0, 0)]

        Range expansion::

            expand_coords('(0,1..3)')
            # Returns: [(0, 1), (0, 2), (0, 3)]

            expand_coords('(1..3,0)')
            # Returns: [(1, 0), (2, 0), (3, 0)]

            expand_coords('(1..2,3..4)')
            # Returns: [(1, 3), (1, 4), (2, 3), (2, 4)]

        Negative and descending ranges::

            expand_coords('(-2..0,1)')
            # Returns: [(-2, 1), (-1, 1), (0, 1)]

            expand_coords('(3..1,0)')
            # Returns: [(3, 0), (2, 0), (1, 0)]

    See Also:
        - :func:`tracesim.yaml_parser.edge_parser.expand_edges`: Edge expansion utility
    """
    s = spec.strip()
    if not (s.startswith("(") and s.endswith(")")):
        raise ValueError(f"Invalid format (missing parentheses): {spec}")
    try:
        x_part, y_part = map(str.strip, s[1:-1].split(",", 1))
    except ValueError:
        raise ValueError(f"Invalid format (need two comma-separated parts): {spec}") from None

    def parse_axis(part: str) -> List[int]:
        """Parse a single axis specification into a list of integers.

        Args:
            part: Axis specification string (e.g., "0", "1..3", "-2..0").

        Returns:
            List of integers in the specified range.

        Raises:
            ValueError: If the axis specification is invalid.
        """
        part = part.replace(" ", "")
        # Match either single int or a..b, allowing negatives
        m_range = re.fullmatch(r"(-?\d+)\.\.(-?\d+)", part)
        if m_range:
            a, b = map(int, m_range.groups())
            step = 1 if a <= b else -1
            return list(range(a, b + step, step))
        m_single = re.fullmatch(r"(-?\d+)", part)
        if m_single:
            return [int(m_single.group(1))]
        raise ValueError(f"Invalid axis spec: {part!r}")

    xs = parse_axis(x_part)
    ys = parse_axis(y_part)
    return [(x, y) for x in xs for y in ys]


class UniqueKeyLoader(yaml.SafeLoader):
    """Custom YAML loader with duplicate key detection and import support.

    Extends yaml.SafeLoader to provide:
    - Duplicate key detection: Raises assertion error if a key appears twice
    - Import directive: Supports "import: filename.yaml" to merge external files
    - System defaults: Supports "use_system_defaults: true" to load default values

    Attributes:
        Inherits all attributes from yaml.SafeLoader.

    Example:
        Loading YAML with duplicate key detection::

            import yaml
            from tracesim.yaml_parser.utils import UniqueKeyLoader

            yaml_content = '''
            ops:
              alu_add:
                type: add
              alu_add:  # This will raise an assertion error
                type: mul
            '''

            # This will fail due to duplicate "alu_add" key
            config = yaml.load(yaml_content, UniqueKeyLoader)

        Using import directive::

            # main.yaml:
            # import: "defaults.yaml"
            # custom_setting: value

            with open("main.yaml", "r") as f:
                config = yaml.load(f, UniqueKeyLoader)
            # Contents of defaults.yaml are merged before custom_setting

        Using system defaults::

            # system.yaml:
            # use_system_defaults: true
            # ops:
            #   custom_op:
            #     type: add

            with open("system.yaml", "r") as f:
                config = yaml.load(f, UniqueKeyLoader)
            # system_defaults.yaml is loaded and merged

    Note:
        Import paths are resolved relative to the directory containing the
        YAML file being loaded. The system_defaults.yaml file is loaded from
        the same directory as this module.

    See Also:
        - :func:`import_file`: Function used to process import directives
        - :func:`parse_system_yaml`: Main system parser using this loader
    """

    def construct_mapping(self, node, deep=False):
        """Construct a mapping from a YAML node with special directive handling.

        Overrides the default construct_mapping to:
        1. Process "import" directives to merge external files
        2. Process "use_system_defaults" to load default values
        3. Detect and reject duplicate keys

        Args:
            node: YAML mapping node to construct.
            deep: Whether to recursively construct nested objects. Defaults to False.

        Returns:
            Constructed mapping dictionary.

        Raises:
            AssertionError: If a duplicate key is detected in the mapping.
            TypeError: If use_system_defaults is not a boolean value.
            FileNotFoundError: If an imported file does not exist.

        Note:
            This method modifies node.value in-place to merge imported content
            before calling the parent class's construct_mapping.
        """
        seen_keys: set = set()
        temp_node_value = []
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key == "import":
                imported_file = self.construct_scalar(value_node)
                imported_file_path = os.path.join(os.path.dirname(self.name), imported_file)
                import_file(imported_file_path, temp_node_value)
            elif key == "use_system_defaults":
                value = self.construct_object(value_node, deep=deep)
                if not isinstance(value, bool):
                    raise TypeError("Please specify True or False for use_system_defaults")
                if value:
                    import_file(
                        str(Path(__file__).parent / "system_defaults.yaml"),
                        temp_node_value,
                    )
            else:
                temp_node_value.append([key_node, value_node])
        node.value = temp_node_value

        for key_node, _value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key == "import":
                continue
            assert key not in seen_keys, f"{key} already present in mapping"
            seen_keys.add(key)
        return super().construct_mapping(node, deep)


def try_eval(inp):
    """Safely evaluate a string expression or return the input unchanged.

    Attempts to evaluate string inputs as Python expressions. If the input is
    not a string, it is returned unchanged. This is useful for parsing YAML
    values that may contain numeric expressions.

    Args:
        inp: Input value to evaluate. Can be any type.

    Returns:
        Evaluated result if inp is a string, otherwise inp unchanged.

    Warning:
        This function uses eval() which can execute arbitrary Python code.
        Only use with trusted input from configuration files, never with
        user-provided data.

    Example:
        Evaluating numeric expressions::

            try_eval("1 + 2")
            # Returns: 3

            try_eval("0.5 * 2")
            # Returns: 1.0

        Non-string inputs::

            try_eval(42)
            # Returns: 42

            try_eval([1, 2, 3])
            # Returns: [1, 2, 3]

    Note:
        This function is primarily used for parsing energy values in system
        YAML files where expressions like "0.5 * base_value" may appear.
    """
    if isinstance(inp, str):
        return eval(inp)
    else:
        return inp
