# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plot option loading, filtering, renaming, and ordering.

This module reads the optional plot-options YAML and applies its regex rules to
active element labels before timeline rendering.

The main entry points are:
    - :func:`load_plot_options`: Parse `order_by`, `rename`, and exclusions.
    - :func:`apply_order_and_rename`: Transform timeline element labels.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

from .models import ElementBars, ExcludeRules, OrderRules, RenameRules


def load_plot_options(config_path: Optional[str]) -> Tuple[OrderRules, RenameRules, ExcludeRules]:
    """Load plot option regex rules from a YAML file.

    Args:
        config_path: Path to the plot options YAML file. If None or empty, no
            rules are loaded.

    Returns:
        Tuple of order regexes, rename regex mapping, and exclusion regexes.

    Raises:
        FileNotFoundError: If `config_path` is provided but does not exist.
    """

    if not config_path:
        return [], {}, []
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with path.open("rb") as file_obj:
        config = yaml.safe_load(file_obj) or {}

    order_by = config.get("order_by")
    rename = config.get("rename")
    exclude = config.get("exclude_nodes")

    parsed_order: List[str] = []
    if isinstance(order_by, Sequence) and not isinstance(order_by, (str, bytes)):
        parsed_order = [str(item) for item in order_by]

    parsed_rename: Dict[str, str] = {}
    if isinstance(rename, dict):
        parsed_rename = {str(pattern): str(replacement) for pattern, replacement in rename.items()}

    parsed_exclude: List[str] = []
    if isinstance(exclude, Sequence) and not isinstance(exclude, (str, bytes)):
        parsed_exclude = [str(pattern) for pattern in exclude]

    return parsed_order, parsed_rename, parsed_exclude


def apply_order_and_rename(
    elements: Sequence[ElementBars],
    order_by: OrderRules,
    rename_rules: RenameRules,
    exclude_rules: ExcludeRules,
) -> List[ElementBars]:
    """Apply exclusion, renaming, and ordering rules to timeline elements.

    Args:
        elements: Timeline entries as `(label, segments)` pairs.
        order_by: Regexes controlling preferred output order.
        rename_rules: Regex-to-replacement mapping for display labels.
        exclude_rules: Regexes for labels to omit.

    Returns:
        Processed timeline entries in display order.

    Note:
        Rename replacements support `$1`-style capture references in addition
        to Python's native replacement syntax.
    """

    def normalize_replacement(template: str) -> str:
        """Convert $1-style capture references into Python's \\g<1> syntax."""

        if "$" not in template:
            return template
        placeholder = "__DOLLAR_PLACEHOLDER__"
        converted = template.replace("$$", placeholder)
        converted = re.sub(r"\$(\d+)", r"\\g<\1>", converted)
        return converted.replace(placeholder, "$")

    compiled_exclude = [re.compile(pattern) for pattern in exclude_rules]
    compiled_rename = [
        (re.compile(pattern), normalize_replacement(replacement))
        for pattern, replacement in rename_rules.items()
    ]
    compiled_order = [re.compile(pattern) for pattern in order_by]

    def should_exclude(label: str) -> bool:
        """Return whether a raw element label matches an exclusion rule."""

        return any(pattern.match(label) for pattern in compiled_exclude)

    def apply_rename(label: str) -> str:
        """Return the first regex-renamed label, or the original label."""

        for pattern, replacement in compiled_rename:
            match = pattern.match(label)
            if match:
                return match.expand(replacement)
        return label

    processed = [
        {"path": label, "label": apply_rename(label), "segments": segments}
        for label, segments in elements
        if not should_exclude(label)
    ]

    if not compiled_order:
        return [(item["label"], item["segments"]) for item in processed]

    mapping = {item["path"]: item for item in processed}
    ordered: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for pattern in compiled_order:
        for path, item in mapping.items():
            if path in seen:
                continue
            if pattern.match(path):
                ordered.append(item)
                seen.add(path)
    for item in processed:
        if item["path"] not in seen:
            ordered.append(item)
    return [(item["label"], item["segments"]) for item in ordered]
