# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for the insert_transfer_params transformation.
"""

import pytest
import tracesim.trace_bindings as traceb
import tracesim.ghl_bindings as ghlb


def _info_argument(value=None, shape=None):
    arg = traceb.argument("info", True, value)
    if shape is not None:
        arg.shape(shape)
    return arg


def _transfer(job_id, *interconnect_names):
    interconnects = [traceb.InterconnectEdge(0, 1, name=name) for name in interconnect_names]
    return traceb.TransferJob(job_id, "none", traceb.SymDim(512), interconnects, [], [[]], -1, -1)


def _dense(job_id, input_arguments):
    return traceb.Job(
        job_id,
        "trace_ops::dense_layer",
        "none",
        traceb.SymDim(512),
        input_arguments,
        [],
        [],
        None,
    )


def _build_graph(dense_arguments):
    """in transfer (0) -> dense (1) -> out transfer (2) -> other transfer (3)."""
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()
    ghlb.add_vertex(_transfer(0, "io<p2p_in>cluster"), graph)
    ghlb.add_vertex(_dense(1, dense_arguments), graph)
    ghlb.add_vertex(_transfer(2, "cluster<p2p_out>io"), graph)
    ghlb.add_vertex(_transfer(3, "npu<memory_link>io"), graph)
    for source, target in [(0, 1), (1, 2), (2, 3)]:
        ghlb.add_edge(source, target, traceb.Dependency(-1, "self"), graph)
    ljg.set_base_graph(graph)
    return ljg


def _apply(ljg, **kwargs):
    kwargs.setdefault("input_interconnects", ["p2p_in"])
    kwargs.setdefault("output_interconnects", ["p2p_out"])
    traceb.apply_transformation(ljg, "insert_transfer_params", **kwargs)


def _arguments(ljg, vertex):
    return ghlb.get_vertex(vertex, ljg.get_base_graph_by_reference()).inputArguments()


@pytest.mark.fast
def test_insert_transfer_params_copies_dense_parameters():
    ljg = _build_graph(
        {
            "mat2": _info_argument(shape=[traceb.SymDim(1024), traceb.SymDim(512)]),
            "L": _info_argument(2),
            "residual": _info_argument(),
        }
    )

    _apply(ljg)

    for vertex in (0, 2):
        arguments = _arguments(ljg, vertex)
        assert arguments["L"].constantValue() == 2
        assert [dim.concreteInt() for dim in arguments["mat2"].shape()] == [1024, 512]
        assert "residual" in arguments
    # Transfers on other interconnects are left alone.
    assert "L" not in _arguments(ljg, 3)

    # A second application is a no-op (idempotent).
    _apply(ljg)
    assert _arguments(ljg, 0)["L"].constantValue() == 2


@pytest.mark.fast
def test_insert_transfer_params_without_residual():
    ljg = _build_graph(
        {"mat2": _info_argument(shape=[traceb.SymDim(8), traceb.SymDim(8)]), "L": _info_argument(1)}
    )

    _apply(ljg)

    assert "residual" not in _arguments(ljg, 0)
    assert "residual" not in _arguments(ljg, 2)


@pytest.mark.fast
def test_insert_transfer_params_requires_interconnect_lists():
    ljg = _build_graph({})

    with pytest.raises(RuntimeError, match="missing required argument 'input_interconnects'"):
        traceb.apply_transformation(ljg, "insert_transfer_params", output_interconnects=["a"])
    with pytest.raises(RuntimeError, match="'output_interconnects' must not be empty"):
        _apply(ljg, output_interconnects=[])


@pytest.mark.fast
def test_insert_transfer_params_dense_without_leaf_config_throws():
    ljg = _build_graph({"mat2": _info_argument(shape=[traceb.SymDim(8)])})

    with pytest.raises(RuntimeError, match="has no 'L' argument"):
        _apply(ljg)


@pytest.mark.fast
@pytest.mark.parametrize(
    "interconnect_name, direction",
    [("io<p2p_in>cluster", "downstream"), ("cluster<p2p_out>io", "upstream")],
)
def test_insert_transfer_params_without_dense_job_throws(interconnect_name, direction):
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()
    ghlb.add_vertex(_transfer(0, interconnect_name), graph)
    ljg.set_base_graph(graph)

    with pytest.raises(RuntimeError, match=f"no dense_layer job {direction}"):
        _apply(ljg)


@pytest.mark.fast
def test_insert_transfer_params_multi_hop_transfer_throws():
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()
    ghlb.add_vertex(_transfer(0, "io<p2p_in>cluster", "cluster<memory_link>npu"), graph)
    ljg.set_base_graph(graph)

    with pytest.raises(RuntimeError, match="expected exactly 1"):
        _apply(ljg)


@pytest.mark.fast
def test_insert_transfer_params_input_mismatch_throws():
    ljg = _build_graph(
        {
            "mat2": _info_argument(shape=[traceb.SymDim(1024), traceb.SymDim(512)]),
            "L": _info_argument(2),
        }
    )
    with pytest.raises(
        RuntimeError,
        match=r"insert_transfer_params: no transfers matched input_interconnects \[wrong_in\]",
    ):
        _apply(ljg, input_interconnects=["wrong_in"])


@pytest.mark.fast
def test_insert_transfer_params_output_mismatch_throws():
    ljg = _build_graph(
        {
            "mat2": _info_argument(shape=[traceb.SymDim(1024), traceb.SymDim(512)]),
            "L": _info_argument(2),
        }
    )
    with pytest.raises(
        RuntimeError,
        match=r"insert_transfer_params: no transfers matched output_interconnects \[wrong_out\]",
    ):
        _apply(ljg, output_interconnects=["wrong_out"])


@pytest.mark.fast
def test_insert_transfer_params_already_annotated_no_throw():
    ljg = _build_graph(
        {
            "mat2": _info_argument(shape=[traceb.SymDim(1024), traceb.SymDim(512)]),
            "L": _info_argument(2),
        }
    )
    _apply(ljg)
    # Running a second time should not raise any errors, even though the graph is already annotated.
    _apply(ljg)
