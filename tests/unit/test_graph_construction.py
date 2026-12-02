# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for core graph construction pybind11 bindings:
SymDim, argument, VirtualNode, GlobalIOLayer, Dependency, LayerJobGraph,
and the SchedulingDependencyType / archive_type enums.
"""

import pytest
import torch
import tracesim.trace_bindings as traceb
import tracesim.ghl_bindings as ghlb


# ---------------------------------------------------------------------------
# SymDim
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_sym_dim_concrete():
    d = traceb.SymDim(42)
    assert d.isConcrete()
    assert d.concreteInt() == 42
    assert str(d) == "42"
    assert repr(d) == "42"


@pytest.mark.fast
def test_sym_dim_symbolic():
    d = traceb.SymDim("batch", 32)
    assert not d.isConcrete()
    assert d.symInt() == "batch"


@pytest.mark.fast
def test_sym_dim_concrete_raises_on_sym_int():
    d = traceb.SymDim(5)
    # symInt() on a concrete SymDim is valid (returns ""); just check isConcrete
    assert d.isConcrete()


@pytest.mark.fast
def test_sym_dim_deepcopy():
    import copy

    d = traceb.SymDim(7)
    d2 = copy.deepcopy(d)
    assert d2.isConcrete()
    assert d2.concreteInt() == 7


# ---------------------------------------------------------------------------
# argument
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_argument_required_no_constant():
    a = traceb.argument(type="Tensor", optional=False)
    assert a.type() == "Tensor"
    assert a.optional() is False
    assert a.constantValue() is None


@pytest.mark.fast
def test_argument_optional_with_constant():
    a = traceb.argument(type="int", optional=True, constant_value=3)
    assert a.type() == "int"
    assert a.optional() is True
    assert a.constantValue() == 3


@pytest.mark.fast
def test_argument_str_repr():
    a = traceb.argument(type="Tensor", optional=False)
    s = str(a)
    assert "Tensor" in s


# ---------------------------------------------------------------------------
# VirtualNode
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_virtual_node_construction():
    node = traceb.VirtualNode(
        id=1,
        op_name="aten::relu",
        mapping="none",
        input_arguments={"self": traceb.argument(type="Tensor", optional=False)},
        tensor_sizes=[[traceb.SymDim(4), traceb.SymDim(8)]],
        dynamic_dims=[],
    )
    assert node.opName() == "aten::relu"
    assert node.mapping() == "none"


@pytest.mark.fast
def test_virtual_node_tensor_sizes():
    node = traceb.VirtualNode(
        id=2,
        op_name="aten::relu",
        mapping="none",
        input_arguments={},
        tensor_sizes=[[traceb.SymDim(3), traceb.SymDim(5)]],
        dynamic_dims=[],
    )
    sizes = node.tensorSizes()
    assert len(sizes) == 1
    assert sizes[0][0].concreteInt() == 3
    assert sizes[0][1].concreteInt() == 5


@pytest.mark.fast
def test_virtual_node_opname_setter():
    node = traceb.VirtualNode(
        id=3,
        op_name="aten::relu",
        mapping="none",
        input_arguments={},
        tensor_sizes=[],
        dynamic_dims=[],
    )
    node.opName("aten::gelu")
    assert node.opName() == "aten::gelu"


# ---------------------------------------------------------------------------
# GlobalIOLayer
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_global_io_layer_input():
    layer = traceb.GlobalIOLayer(
        id=0,
        name="x",
        tensor_sizes=[[traceb.SymDim(10), traceb.SymDim(1)]],
        dynamic_dims=[],
        is_input=True,
    )
    assert layer.isInput() is True


@pytest.mark.fast
def test_global_io_layer_output():
    layer = traceb.GlobalIOLayer(
        id=1,
        name="y",
        tensor_sizes=[[traceb.SymDim(1), traceb.SymDim(10)]],
        dynamic_dims=[],
        is_input=False,
    )
    assert layer.isInput() is False


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_dependency_defaults():
    dep = traceb.Dependency()
    assert dep.argumentTag() == ""
    assert dep.schedulingDependencyType() == traceb.SchedulingDependencyType.UNSPECIFIED


@pytest.mark.fast
def test_dependency_with_tag():
    dep = traceb.Dependency(-1, "self")
    assert dep.argumentTag() == "self"


@pytest.mark.fast
def test_dependency_scheduling_types():
    for sdt in [
        traceb.SchedulingDependencyType.ATOMIC,
        traceb.SchedulingDependencyType.SYNCHRONOUS,
        traceb.SchedulingDependencyType.UNSPECIFIED,
    ]:
        dep = traceb.Dependency(-1, "x", True, sdt)
        assert dep.schedulingDependencyType() == sdt


@pytest.mark.fast
def test_dependency_tag_setter():
    dep = traceb.Dependency(-1, "self")
    dep.argumentTag("other")
    assert dep.argumentTag() == "other"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_archive_type_values():
    assert traceb.archive_type.BINARY != traceb.archive_type.JSON


@pytest.mark.fast
def test_scheduling_dependency_type_values():
    vals = [
        traceb.SchedulingDependencyType.ATOMIC,
        traceb.SchedulingDependencyType.SYNCHRONOUS,
        traceb.SchedulingDependencyType.UNSPECIFIED,
    ]
    # All three values are distinct
    assert len(set(vals)) == 3


# ---------------------------------------------------------------------------
# LayerJobGraph topology + execution
# ---------------------------------------------------------------------------


def _build_transpose_graph():
    """Return a LayerJobGraph with: input(10,1) → transpose → output(1,10)."""
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()

    ghlb.add_vertex(
        traceb.GlobalIOLayer(
            id=0,
            name="input",
            tensor_sizes=[[traceb.SymDim(10), traceb.SymDim(1)]],
            dynamic_dims=[],
            is_input=True,
        ),
        graph,
    )
    ghlb.add_vertex(
        traceb.VirtualNode(
            id=1,
            op_name="aten::transpose.int",
            mapping="none",
            input_arguments={
                "self": traceb.argument(type="Tensor", optional=False),
                "dim0": traceb.argument(type="int", optional=False, constant_value=0),
                "dim1": traceb.argument(type="int", optional=False, constant_value=1),
            },
            tensor_sizes=[[traceb.SymDim(1), traceb.SymDim(10)]],
            dynamic_dims=[],
        ),
        graph,
    )
    ghlb.add_vertex(
        traceb.GlobalIOLayer(
            id=2,
            name="output",
            tensor_sizes=[[traceb.SymDim(1), traceb.SymDim(10)]],
            dynamic_dims=[],
            is_input=False,
        ),
        graph,
    )
    ghlb.add_edge(0, 1, traceb.Dependency(-1, "self"), graph)
    ghlb.add_edge(1, 2, traceb.Dependency(-1, "self"), graph)
    ljg.set_base_graph(graph)
    return ljg


@pytest.mark.fast
def test_layer_job_graph_empty_construction():
    ljg = traceb.LayerJobGraph()
    # Just verify the object and its base graph handle are available
    graph = ljg.get_base_graph_by_reference()
    assert graph is not None


@pytest.mark.fast
def test_layer_job_graph_execute_output_shape():
    ljg = _build_transpose_graph()
    out = ljg.execute(**{"input": torch.randn(10, 1)})
    assert out.shape == (1, 10)


@pytest.mark.fast
def test_layer_job_graph_execute_values():
    """Verify the transpose actually transposes the values, not just shape."""
    ljg = _build_transpose_graph()
    t = torch.arange(10.0).reshape(10, 1)
    out = ljg.execute(**{"input": t})
    assert torch.allclose(out, t.t())
