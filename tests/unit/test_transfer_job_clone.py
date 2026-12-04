# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for TransferJob.clone().
"""

import pytest
import tracesim.trace_bindings as traceb
import tracesim.ghl_bindings as ghlb


def _transfer(job_id, interconnect_name):
    interconnect = traceb.InterconnectEdge(0, 1, name=interconnect_name)
    return traceb.TransferJob(job_id, "none", traceb.SymDim(512), [interconnect], [], [[]], -1, -1)


def _annotated_transfer():
    """Builds in transfer -> dense -> out transfer and returns the in transfer after insert_transfer_params annotated it."""
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()
    mat2 = traceb.argument("info", True, None)
    mat2.shape([traceb.SymDim(1024), traceb.SymDim(512)])
    dense_arguments = {"mat2": mat2, "L": traceb.argument("info", True, 2)}
    ghlb.add_vertex(_transfer(0, "io<p2p_in>cluster"), graph)
    ghlb.add_vertex(
        traceb.Job(
            1, "trace_ops::dense_layer", "none", traceb.SymDim(512), dense_arguments, [], [], None
        ),
        graph,
    )
    ghlb.add_vertex(_transfer(2, "cluster<p2p_out>io"), graph)
    for source, target in [(0, 1), (1, 2)]:
        ghlb.add_edge(source, target, traceb.Dependency(-1, "self"), graph)
    ljg.set_base_graph(graph)
    traceb.apply_transformation(
        ljg,
        "insert_transfer_params",
        input_interconnects=["p2p_in"],
        output_interconnects=["p2p_out"],
    )
    return ghlb.get_vertex(0, ljg.get_base_graph_by_reference())


@pytest.mark.fast
def test_transfer_job_clone_preserves_input_arguments():
    transfer = _annotated_transfer()
    assert transfer.inputArguments()["L"].constantValue() == 2

    cloned = transfer.clone()

    assert isinstance(cloned, traceb.TransferJob)
    assert set(cloned.inputArguments()) == set(transfer.inputArguments()) == {"self", "mat2", "L"}
    assert cloned.inputArguments()["L"].constantValue() == 2
    assert [dim.concreteInt() for dim in cloned.inputArguments()["mat2"].shape()] == [1024, 512]
    assert cloned.mapping() == transfer.mapping()
