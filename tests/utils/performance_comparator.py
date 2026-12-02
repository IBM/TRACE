# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Utilities for extracting, normalizing, and comparing performance YAML files."""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import yaml


def _normalize_name(name: str) -> str:
    """Strip memory addresses or ephemeral integer IDs if needed, e.g. foo_123 -> foo."""
    return re.sub(r"_\d+$", "", name)


def load_performance_yaml(path_or_dict: Union[str, Path, dict]) -> dict:
    """Load a performance YAML file or return the dictionary if already parsed."""
    if isinstance(path_or_dict, dict):
        return path_or_dict
    path = Path(path_or_dict)
    if not path.is_file():
        raise FileNotFoundError(f"Performance YAML file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def extract_active_components(
    data: dict, normalize_keys: bool = False
) -> Dict[str, Dict[str, Any]]:
    """Traverse the performance YAML tree and extract leaf components with active_cycles or energy.

    Returns a flat dictionary mapping hierarchical component paths to their metrics:
    {
        "system.top_node.mvm_macro.io_landing_pad.out_cat": {
            "active_cycles": [[352, 352], ...],
            "dynamic_energy": 0.0,
            "static_energy": 0.0,
            "area": 0.0,
            "gatable": False
        }
    }
    """
    results: Dict[str, Dict[str, Any]] = {}

    def _traverse(node: Any, current_path: List[str]):
        if isinstance(node, dict):
            # Check if this dictionary represents a leaf resource / interconnect with metrics
            has_metrics = any(
                k in node for k in ("active_cycles", "dynamic_energy", "static_energy", "area")
            )
            if has_metrics:
                path_str = ".".join(
                    _normalize_name(p) if normalize_keys else p for p in current_path
                )
                results[path_str] = {
                    "active_cycles": sorted([list(r) for r in node.get("active_cycles", [])]),
                    "dynamic_energy": float(node.get("dynamic_energy", 0.0)),
                    "static_energy": float(node.get("static_energy", 0.0)),
                    "area": float(node.get("area", 0.0)),
                    "gatable": bool(node.get("gatable", False)),
                }
            for key, val in node.items():
                if isinstance(val, (dict, list)):
                    _traverse(val, current_path + [str(key)])
        elif isinstance(node, list):
            for i, val in enumerate(node):
                if isinstance(val, (dict, list)):
                    _traverse(val, current_path + [str(i)])

    _traverse(data, [])
    return results


def get_schedule_summary(data: dict) -> Dict[str, Any]:
    """Compute top-level summary metrics from a performance dictionary."""
    components = extract_active_components(data, normalize_keys=True)
    total_dynamic_energy = 0.0
    total_static_energy = 0.0
    max_cycle = 0.0
    min_cycle = float("inf")
    total_active_intervals = 0

    for metrics in components.values():
        total_dynamic_energy += metrics["dynamic_energy"]
        total_static_energy += metrics["static_energy"]
        for start, end in metrics["active_cycles"]:
            total_active_intervals += 1
            if start < min_cycle:
                min_cycle = start
            if end > max_cycle:
                max_cycle = end

    if min_cycle == float("inf"):
        min_cycle = 0.0

    return {
        "num_components": len(components),
        "total_active_intervals": total_active_intervals,
        "makespan_cycles": max_cycle,
        "start_cycle": min_cycle,
        "total_dynamic_energy": total_dynamic_energy,
        "total_static_energy": total_static_energy,
    }


def compare_performance_data(
    actual: Union[str, Path, dict],
    expected: Union[str, Path, dict],
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-5,
    normalize_keys: bool = True,
    check_cycles: bool = True,
    check_energy: bool = True,
) -> Tuple[bool, List[str]]:
    """Compare actual performance output against expected/golden output.

    Returns:
        (is_match, list_of_discrepancy_messages)
    """
    actual_dict = load_performance_yaml(actual)
    expected_dict = load_performance_yaml(expected)

    actual_comps = extract_active_components(actual_dict, normalize_keys=normalize_keys)
    expected_comps = extract_active_components(expected_dict, normalize_keys=normalize_keys)

    diffs: List[str] = []

    actual_keys = set(actual_comps.keys())
    expected_keys = set(expected_comps.keys())

    missing_in_actual = expected_keys - actual_keys
    extra_in_actual = actual_keys - expected_keys

    if missing_in_actual:
        diffs.append(
            f"Components missing in actual run ({len(missing_in_actual)}): {sorted(missing_in_actual)[:5]}..."
        )
    if extra_in_actual:
        diffs.append(
            f"Unexpected extra components in actual run ({len(extra_in_actual)}): {sorted(extra_in_actual)[:5]}..."
        )

    common_keys = sorted(actual_keys & expected_keys)
    for key in common_keys:
        act = actual_comps[key]
        exp = expected_comps[key]

        if check_cycles:
            act_cycles = act["active_cycles"]
            exp_cycles = exp["active_cycles"]
            if act_cycles != exp_cycles:
                diffs.append(
                    f"Component '{key}' active_cycles mismatch: actual={act_cycles} vs expected={exp_cycles}"
                )

        if check_energy:
            for energy_key in ("dynamic_energy", "static_energy"):
                act_val = act[energy_key]
                exp_val = exp[energy_key]
                if not math.isclose(act_val, exp_val, rel_tol=rel_tol, abs_tol=abs_tol):
                    diffs.append(
                        f"Component '{key}' {energy_key} mismatch: actual={act_val} vs expected={exp_val}"
                    )

    is_match = len(diffs) == 0
    return is_match, diffs
