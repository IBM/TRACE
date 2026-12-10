# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

from tests.utils.performance_comparator import (
    compare_performance_data,
    get_schedule_summary,
)


def test_extract_and_compare_identical():
    data1 = {
        "system_1": {
            "node_1": {
                "alu_1": {
                    "active_cycles": [[0, 10], [20, 30]],
                    "dynamic_energy": 5.0,
                    "static_energy": 1.2,
                }
            }
        }
    }
    data2 = {
        "system_2": {
            "node_2": {
                "alu_2": {
                    "active_cycles": [[0, 10], [20, 30]],
                    "dynamic_energy": 5.0,
                    "static_energy": 1.2,
                }
            }
        }
    }

    match, diffs = compare_performance_data(data1, data2, normalize_keys=True)
    assert match is True
    assert len(diffs) == 0

    summary = get_schedule_summary(data1)
    assert summary["num_components"] == 1
    assert summary["total_active_intervals"] == 2
    assert summary["makespan_cycles"] == 30
    assert summary["total_dynamic_energy"] == 5.0


def test_compare_detects_cycle_mismatch():
    data1 = {
        "system": {
            "node": {
                "alu": {
                    "active_cycles": [[0, 10]],
                    "dynamic_energy": 5.0,
                    "static_energy": 1.2,
                }
            }
        }
    }
    data2 = {
        "system": {
            "node": {
                "alu": {
                    "active_cycles": [[0, 12]],
                    "dynamic_energy": 5.0,
                    "static_energy": 1.2,
                }
            }
        }
    }

    match, diffs = compare_performance_data(data1, data2)
    assert match is False
    assert any("active_cycles mismatch" in d for d in diffs)


def test_compare_detects_energy_mismatch():
    data1 = {
        "system": {
            "node": {
                "alu": {
                    "active_cycles": [[0, 10]],
                    "dynamic_energy": 5.0,
                    "static_energy": 1.2,
                }
            }
        }
    }
    data2 = {
        "system": {
            "node": {
                "alu": {
                    "active_cycles": [[0, 10]],
                    "dynamic_energy": 7.5,
                    "static_energy": 1.2,
                }
            }
        }
    }

    match, diffs = compare_performance_data(data1, data2)
    assert match is False
    assert any("dynamic_energy mismatch" in d for d in diffs)
