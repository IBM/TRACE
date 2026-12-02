# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for system/hardware model pybind11 bindings:
Coordinate2D, Op, InterconnectEdge, StatefulResourceNode,
MappingPreference and InterconnectEdgeType enums,
and a smoke test that loads the MLP system YAML.
"""

import os
import shutil
from pathlib import Path

import pytest
import tracesim.trace_bindings as traceb

MLP_YAML_DIR = Path(__file__).resolve().parents[2] / "examples" / "MLP" / "yaml"


# ---------------------------------------------------------------------------
# Coordinate2D
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_coordinate2d_from_ints():
    c = traceb.Coordinate2D(2, 3)
    assert c.x() == 2
    assert c.y() == 3


@pytest.mark.fast
def test_coordinate2d_from_pair():
    c = traceb.Coordinate2D((4, 5))
    assert c.x() == 4
    assert c.y() == 5


@pytest.mark.fast
def test_coordinate2d_equality():
    a = traceb.Coordinate2D(1, 2)
    b = traceb.Coordinate2D(1, 2)
    c = traceb.Coordinate2D(1, 3)
    assert a == b
    assert not (a == c)


@pytest.mark.fast
def test_coordinate2d_ordering():
    a = traceb.Coordinate2D(0, 0)
    b = traceb.Coordinate2D(1, 0)
    assert a < b
    assert a <= b
    assert b > a
    assert b >= a


@pytest.mark.fast
def test_coordinate2d_str_repr():
    c = traceb.Coordinate2D(3, 7)
    assert "3" in str(c)
    assert "7" in str(c)
    assert "Coordinate2D" in repr(c)


# ---------------------------------------------------------------------------
# MappingPreference enum
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_mapping_preference_values():
    vals = [
        traceb.MappingPreference.ANALOG,
        traceb.MappingPreference.DIGITAL,
        traceb.MappingPreference.ANY,
    ]
    assert len(set(vals)) == 3


# ---------------------------------------------------------------------------
# InterconnectEdgeType enum
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_interconnect_edge_type_values():
    vals = [
        traceb.InterconnectEdgeType.UNI,
        traceb.InterconnectEdgeType.BI,
        traceb.InterconnectEdgeType.DUAL,
    ]
    assert len(set(vals)) == 3


# ---------------------------------------------------------------------------
# Op
# ---------------------------------------------------------------------------


def _make_op(**overrides):
    """Build a minimal Op with sensible defaults."""
    defaults = {
        "id": 0,
        "name": "test_op",
        "type": "add",
        "width": 32,
        "pipeline_stages": 0,
        "base_latency": 10,
        "pipeline_latency": 10,
        "static_energy": 0.1,
        "dynamic_energy": 0.5,
        "area": 1.0,
        "stationary": False,
        "staging": False,
        "gatable": False,
    }
    defaults.update(overrides)
    return traceb.Op(**defaults)


@pytest.mark.fast
def test_op_construction():
    op = _make_op()
    assert op.width() == 32
    assert op.area() == pytest.approx(1.0)
    assert op.stationary() is False


@pytest.mark.fast
def test_op_pipeline_stages_accessor():
    op = _make_op(pipeline_stages=4)
    assert op.pipelineStages() == 4


@pytest.mark.fast
def test_op_pipeline_stages_setter():
    op = _make_op(pipeline_stages=0)
    op.pipelineStages(8)
    assert op.pipelineStages() == 8


# ---------------------------------------------------------------------------
# InterconnectEdge
# ---------------------------------------------------------------------------


def _make_interconnect(**overrides):
    defaults = {"src": 0, "trg": 1, "name": "bus", "type": "bus", "width": 64, "base_latency": 30}
    defaults.update(overrides)
    return traceb.InterconnectEdge(**defaults)


@pytest.mark.fast
def test_interconnect_edge_construction():
    ie = _make_interconnect()
    assert ie.width() == 64
    assert ie.base_latency() == 30


@pytest.mark.fast
def test_interconnect_edge_default_channels():
    ie = _make_interconnect()
    assert ie.channels() == 1


@pytest.mark.fast
def test_interconnect_edge_channels_setter():
    ie = _make_interconnect()
    ie.channels(4)
    assert ie.channels() == 4


@pytest.mark.fast
def test_interconnect_edge_type_bi():
    ie = _make_interconnect(interconnect_edge_type=traceb.InterconnectEdgeType.BI)
    assert ie.width() == 64  # just confirm construction with explicit type


@pytest.mark.fast
def test_interconnect_edge_pipeline_stages_setter():
    ie = _make_interconnect(pipeline_stages=2)
    assert ie.pipelineStages() == 2
    ie.pipelineStages(5)
    assert ie.pipelineStages() == 5


# ---------------------------------------------------------------------------
# StatefulResourceNode
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_stateful_resource_node_construction():
    node = traceb.StatefulResourceNode(name="mem", type="sram", base_latency=5)
    # Just verify it constructs without error — no further public API exposed
    assert node is not None


# ---------------------------------------------------------------------------
# System YAML smoke test
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_system_yaml_load(tmp_path):
    """Load the MLP example system YAML and verify basic properties."""
    # Copy YAML to tmp_path so the system parser resolves relative paths correctly
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    shutil.copytree(MLP_YAML_DIR, work_dir / "yaml")

    (work_dir / "debug").mkdir()

    orig_cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        from tracesim.yaml_parser.system import parse_system_yaml

        system = parse_system_yaml("yaml/system.yaml")
        system.verify()

        # The system should expose at least one op and one implementation
        assert len(system.ops()) > 0
        assert len(system.implementations()) > 0
    finally:
        os.chdir(orig_cwd)
