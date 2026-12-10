# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import tracesim.trace_bindings as traceb


@pytest.mark.fast
def test_simple_serialization(tmp_path):
    import tracesim.ghl_bindings as ghlb

    layer_job_graph = traceb.LayerJobGraph()
    graph = layer_job_graph.get_base_graph_by_reference()
    ghlb.add_vertex(
        traceb.GlobalIOLayer(
            id=0,
            name="input",
            tensor_sizes=[[traceb.SymDim(10), traceb.SymDim(1)]],
            dynamic_dims=[],
            is_input=True,
            list=False,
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
    layer_job_graph.set_base_graph(graph)
    assert layer_job_graph.execute(**{"input": torch.randn(10, 1)}).shape == (1, 10)

    graph_path = str(tmp_path / "graph.json")
    layer_job_graph.save_graph(graph_path, traceb.archive_type.JSON)
    layer_job_graph = traceb.LayerJobGraph()
    layer_job_graph.load_graph(graph_path, traceb.archive_type.JSON)
    assert layer_job_graph.execute(**{"input": torch.randn(10, 1)}).shape == (1, 10)
