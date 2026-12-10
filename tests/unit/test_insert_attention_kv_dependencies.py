# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for the insert_attention_kv_dependencies transformation.
"""

import pytest
import tracesim.trace_bindings as traceb
import tracesim.ghl_bindings as ghlb


@pytest.mark.fast
def test_insert_attention_kv_dependencies_missing_tags_throws():
    # Construct a LayerJobGraph
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()

    # Attention job with no K or V inputs
    # Positional args: id, op_name, mapping, width, input_arguments, tensor_sizes, dynamic_dims, resource
    job = traceb.Job(
        0,
        "trace_ops::attention",
        "npu_attention",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job, graph)
    ljg.set_base_graph(graph)

    # Applying the transformation must raise RuntimeError because of missing K/V tags
    with pytest.raises(RuntimeError) as exc_info:
        traceb.apply_transformation(ljg, "insert_attention_kv_dependencies")

    assert "missing an inbound edge tagged" in str(exc_info.value)


@pytest.mark.fast
def test_insert_attention_kv_dependencies_success():
    # Construct a LayerJobGraph
    ljg = traceb.LayerJobGraph()
    graph = ljg.get_base_graph_by_reference()

    # Layer 0 Attention (Job ID 0)
    job_0 = traceb.Job(
        0,
        "trace_ops::attention",
        "npu_attention",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_0, graph)

    # Layer 0 K transfer (Job ID 1)
    job_1 = traceb.Job(
        1,
        "aten::alias",
        "none",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_1, graph)

    # Layer 0 V transfer (Job ID 2)
    job_2 = traceb.Job(
        2,
        "aten::alias",
        "none",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_2, graph)

    # Add edges from K and V transfers to Attention (IDs: 1 -> 0, 2 -> 0)
    ghlb.add_edge(
        1, 0, traceb.Dependency(-1, "arg5_1", True, traceb.SchedulingDependencyType.ATOMIC), graph
    )
    ghlb.add_edge(
        2, 0, traceb.Dependency(-1, "arg11_1", True, traceb.SchedulingDependencyType.ATOMIC), graph
    )

    # Layer 1 Attention (Job ID 3)
    job_3 = traceb.Job(
        3,
        "trace_ops::attention",
        "npu_attention",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_3, graph)

    # Layer 1 K transfer (Job ID 4)
    job_4 = traceb.Job(
        4,
        "aten::alias",
        "none",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_4, graph)

    # Layer 1 V transfer (Job ID 5)
    job_5 = traceb.Job(
        5,
        "aten::alias",
        "none",
        traceb.SymDim(512),
        {},
        [],
        [],
        None,
    )
    ghlb.add_vertex(job_5, graph)

    # Add edges from K and V transfers to Attention (IDs: 4 -> 3, 5 -> 3)
    ghlb.add_edge(
        4, 3, traceb.Dependency(-1, "arg5_1", True, traceb.SchedulingDependencyType.ATOMIC), graph
    )
    ghlb.add_edge(
        5, 3, traceb.Dependency(-1, "arg11_1", True, traceb.SchedulingDependencyType.ATOMIC), graph
    )

    ljg.set_base_graph(graph)

    # Apply the transformation!
    traceb.apply_transformation(ljg, "insert_attention_kv_dependencies")

    # Verify we can execute or that the base graph has been updated successfully
    updated_graph = ljg.get_base_graph_by_reference()
    assert updated_graph is not None
